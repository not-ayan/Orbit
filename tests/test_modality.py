"""
Unit tests for physical modality-grouped sensor projections (ORBIT Phase 4).
"""

import torch

from orbit.adaptation.modality import (
    classify_sensor_modality,
    infer_sensor_modality_groups,
    ModalityGroupedInputProjection,
    ModalityGroupedReconstructionHead,
)
from orbit.adaptation.adapter import AdaptedTransformerModel, AdaptationMode


def test_classify_and_infer_modality_groups():
    sensors = [
        "FIT101",
        "2_FIC_101_PV",
        "LIT101",
        "PIT501",
        "DPIT301",
        "LEAK_DIFF_PRESSURE",
        "AIT201",
        "MV101",
        "P101",
        "PLC1",
        "TOTAL_CONS_REQUIRED_FLOW",
    ]
    assert classify_sensor_modality("FIT101") == "flow"
    assert classify_sensor_modality("LIT101") == "level"
    assert classify_sensor_modality("DPIT301") == "pressure"
    assert classify_sensor_modality("LEAK_DIFF_PRESSURE") == "pressure"
    assert classify_sensor_modality("AIT201") == "analytical"
    assert classify_sensor_modality("MV101") == "actuator"
    assert classify_sensor_modality("TOTAL_CONS_REQUIRED_FLOW") == "other"

    groups = infer_sensor_modality_groups(sensors)
    assert groups["flow"] == [0, 1]
    assert groups["level"] == [2]
    assert groups["pressure"] == [3, 4, 5]
    assert groups["analytical"] == [6]
    assert groups["actuator"] == [7, 8, 9]
    assert groups["other"] == [10]


def test_modality_grouped_projection_and_adapted_model():
    sensors = ["FIT101", "LIT101", "PIT501", "AIT201", "MV101", "P101"]
    B, L, F = 4, 32, len(sensors)

    proj = ModalityGroupedInputProjection(sensor_columns=sensors, d_model=32, dropout=0.0)
    head = ModalityGroupedReconstructionHead(sensor_columns=sensors, d_model=32)

    x = torch.randn(B, L, F)
    h = proj(x)
    assert h.shape == (B, L, 32)
    x_hat = head(h)
    assert x_hat.shape == (B, L, F)

    model = AdaptedTransformerModel(
        target_dim=F,
        target_sensor_columns=sensors,
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        d_adapter=8,
        mode=AdaptationMode.ADAPTER,
        use_modality_grouping=True,
    )
    out = model(x)
    assert out.shape == (B, L, F)
    out.mean().backward()
    for p in model.transformer_encoder.parameters():
        assert p.grad is None
    for p in model.target_projection.parameters():
        assert p.grad is not None
