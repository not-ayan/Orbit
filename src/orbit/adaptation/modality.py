"""
Physical Modality-Grouped Sensor Projections for Industrial Telemetry (ORBIT Phase 4).

Groups SCADA/PLC tags by physical instrumentation modality:
- flow:       FIT, FIC, FQ
- level:      LIT, LT, LS
- pressure:   PIT, DPIT, PIC, LEAK_DIFF_PRESSURE
- analytical: AIT
- actuator:   MV, P[0-9], UV, MCV, SV, PLC, P1SA, PUMP, VALVE
- other:      remaining continuous/plant channels

Each active modality group receives a dedicated linear projection into a partitioned
subspace of the shared Transformer latent dimension `d_model`, followed by cross-group
mixing and LayerNorm.
"""

import re
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


MODALITY_ORDER = ("flow", "level", "pressure", "analytical", "actuator", "other")

_MODALITY_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("flow", re.compile(r"(?:^|_)(FIT|FIC|FQ)\d*", re.IGNORECASE)),
    ("level", re.compile(r"(?:^|_)(LIT|LT|LS)\d*", re.IGNORECASE)),
    ("pressure", re.compile(r"(?:^|_)(DPIT|PIT|PIC)\d*|LEAK_DIFF_PRESSURE", re.IGNORECASE)),
    ("analytical", re.compile(r"(?:^|_)AIT\d*", re.IGNORECASE)),
    ("actuator", re.compile(r"(?:^|_)(MCV|MV|SV|UV|PLC|P1SA|P\d+)", re.IGNORECASE)),
)


def classify_sensor_modality(sensor_name: str) -> str:
    """Classifies an industrial sensor tag into its physical modality group."""
    for modality, pattern in _MODALITY_PATTERNS:
        if pattern.search(sensor_name):
            return modality
    return "other"


def infer_sensor_modality_groups(sensor_columns: List[str]) -> Dict[str, List[int]]:
    """
    Maps each physical modality name to the sorted list of channel indices in `sensor_columns`.
    Only non-empty groups are included.
    """
    groups: Dict[str, List[int]] = {}
    for idx, name in enumerate(sensor_columns):
        mod = classify_sensor_modality(name)
        groups.setdefault(mod, []).append(idx)
    return {m: groups[m] for m in MODALITY_ORDER if m in groups}


def _allocate_group_dims(groups: Dict[str, List[int]], d_model: int) -> Dict[str, int]:
    """Allocates `d_model` latent dimensions across active modality groups (sum == d_model)."""
    active = list(groups.keys())
    if not active:
        return {}
    n_groups = len(active)
    if d_model < n_groups:
        raise ValueError(f"d_model ({d_model}) must be >= number of active modality groups ({n_groups}).")

    total_sensors = sum(len(v) for v in groups.values())
    alloc: Dict[str, int] = {}
    remaining = d_model

    # Guarantee at least 1 dimension per group, then distribute proportionally
    for i, m in enumerate(active):
        if i == n_groups - 1:
            alloc[m] = remaining
        else:
            share = max(1, int(round(d_model * (len(groups[m]) / total_sensors))))
            max_allowed = remaining - (n_groups - 1 - i)
            share = min(share, max_allowed)
            alloc[m] = share
            remaining -= share
    return alloc


class ModalityGroupedInputProjection(nn.Module):
    """
    Projects each physical sensor modality independently into a dedicated latent subspace
    before mixing into `d_model` with LayerNorm.
    """

    def __init__(
        self,
        sensor_columns: List[str],
        d_model: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.sensor_columns = list(sensor_columns)
        self.input_dim = len(sensor_columns)
        self.d_model = d_model

        self.groups = infer_sensor_modality_groups(self.sensor_columns)
        self.group_dims = _allocate_group_dims(self.groups, d_model)

        self.group_projs = nn.ModuleDict()
        for mod, indices in self.groups.items():
            self.register_buffer(f"idx_{mod}", torch.tensor(indices, dtype=torch.long))
            self.group_projs[mod] = nn.Sequential(
                nn.Linear(len(indices), self.group_dims[mod]),
                nn.GELU(),
            )

        self.mix = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Telemetry tensor of shape (B, L, F)
        Returns:
            Latent tensor of shape (B, L, d_model)
        """
        parts = []
        for mod in self.groups:
            idx_buf = getattr(self, f"idx_{mod}")
            x_mod = x.index_select(dim=-1, index=idx_buf)
            parts.append(self.group_projs[mod](x_mod))
        h = torch.cat(parts, dim=-1)
        return self.mix(h)


class ModalityGroupedReconstructionHead(nn.Module):
    """
    Reconstructs each physical sensor modality from its latent representation.
    """

    def __init__(
        self,
        sensor_columns: List[str],
        d_model: int = 64,
    ):
        super().__init__()
        self.sensor_columns = list(sensor_columns)
        self.output_dim = len(sensor_columns)
        self.d_model = d_model
        self.groups = infer_sensor_modality_groups(self.sensor_columns)

        self.group_heads = nn.ModuleDict()
        for mod, indices in self.groups.items():
            self.register_buffer(f"idx_{mod}", torch.tensor(indices, dtype=torch.long))
            self.group_heads[mod] = nn.Linear(d_model, len(indices))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: Latent tensor of shape (B, L, d_model)
        Returns:
            Reconstructed telemetry of shape (B, L, F)
        """
        B, L, _ = h.shape
        out = torch.zeros(B, L, self.output_dim, device=h.device, dtype=h.dtype)
        for mod in self.groups:
            idx_buf = getattr(self, f"idx_{mod}")
            out.index_copy_(dim=-1, index=idx_buf, source=self.group_heads[mod](h))
        return out


__all__ = [
    "MODALITY_ORDER",
    "classify_sensor_modality",
    "infer_sensor_modality_groups",
    "ModalityGroupedInputProjection",
    "ModalityGroupedReconstructionHead",
]
