"""
Adaptation and transfer modules for ORBIT.
"""

from orbit.adaptation.adapter import (
    AdaptationMode,
    TemporalAdapterLayer,
    AdaptedTransformerModel,
)
from orbit.adaptation.modality import (
    MODALITY_ORDER,
    classify_sensor_modality,
    infer_sensor_modality_groups,
    ModalityGroupedInputProjection,
    ModalityGroupedReconstructionHead,
)
from orbit.adaptation.transfer import (
    partition_target_budget,
)

__all__ = [
    "AdaptationMode",
    "TemporalAdapterLayer",
    "AdaptedTransformerModel",
    "MODALITY_ORDER",
    "classify_sensor_modality",
    "infer_sensor_modality_groups",
    "ModalityGroupedInputProjection",
    "ModalityGroupedReconstructionHead",
    "partition_target_budget",
]

