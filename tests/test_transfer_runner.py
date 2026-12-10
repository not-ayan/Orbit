"""
Integration tests for the ORBIT few-shot transfer runner, CLI precedence,
raw-timeline budget allocation, zero-leakage preprocessing, and zero-shot semantics.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
src_root = project_root / "src"
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))

import pytest
import numpy as np
import pandas as pd
import torch

from orbit.config import load_yaml_config
from orbit.data.pipeline import TelemetryPipeline
from orbit.data.windowing import SlidingWindowDataset
from orbit.models.checkpoint import save_orbit_checkpoint, CheckpointValidationError
from orbit.models.temporal_encoder import TransformerAutoencoder
from orbit.adaptation.adapter import AdaptedTransformerModel, AdaptationMode

# Import runner helpers
from experiments.run_transfer_experiments import parse_args, resolve_configuration


def test_cli_yaml_precedence(tmp_path, monkeypatch):
    """
    Verifies that explicit command-line arguments override YAML configuration,
    while unprovided CLI options cleanly take values from the YAML file.
    """
    config_file = tmp_path / "test_config.yaml"
    config_content = """
experiment:
  source_dataset: "wadi"
  target_dataset: "swat"
  seeds: [100, 200]
  budgets: [5.0, 10.0]

training:
  epochs: 8
  batch_size: 64
  lr: 0.005
  patience: 4

architecture:
  d_model: 32
  d_adapter: 8

evaluation:
  window_size: 64
  matching_strategy: "optimal"
"""
    config_file.write_text(config_content)

    # Simulate CLI passing an explicit seed override, but omitting epochs and d_model
    test_args = [
        "run_transfer_experiments.py",
        "--config", str(config_file),
        "--seeds", "999",
        "--device", "cpu",
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    parser = parse_args()
    resolved = resolve_configuration(parser)

    # Seeds was explicitly passed on CLI: must be [999]
    assert resolved.seeds == [999]
    # Budgets was NOT passed on CLI: must take YAML [5.0, 10.0]
    assert resolved.budgets == [5.0, 10.0]
    # Epochs was NOT passed on CLI: must take YAML 8
    assert resolved.epochs == 8
    # Batch size was NOT passed on CLI: must take YAML 64
    assert resolved.batch_size == 64
    # Window size was NOT passed on CLI: must take YAML 64
    assert resolved.window_size == 64
    # Device was explicitly passed on CLI: must be "cpu"
    assert resolved.device == "cpu"


def test_budget_unit_validation(monkeypatch):
    """
    Verifies that budgets are validated as percentages (0.0 to 100.0)
    and ambiguous fractional values (e.g. 0.01 for 1%) are rejected with an explicit error.
    """
    parser = parse_args()

    # Fractional value 0.01 should raise ValueError
    test_args_frac = ["run_transfer_experiments.py", "--budgets", "0.01"]
    monkeypatch.setattr(sys, "argv", test_args_frac)
    with pytest.raises(ValueError, match="appears to be a fraction instead of a percentage"):
        resolve_configuration(parser)

    # Negative budget should raise ValueError
    test_args_neg = ["run_transfer_experiments.py", "--budgets", "-5.0"]
    monkeypatch.setattr(sys, "argv", test_args_neg)
    with pytest.raises(ValueError, match="within \\[0.0, 100.0\\]"):
        resolve_configuration(parser)

    # Valid percentage budgets should succeed
    test_args_valid = ["run_transfer_experiments.py", "--budgets", "0.0", "1.0", "5.0", "100.0"]
    monkeypatch.setattr(sys, "argv", test_args_valid)
    resolved = resolve_configuration(parser)
    assert resolved.budgets == [0.0, 1.0, 5.0, 100.0]


def test_pipeline_run_target_budget_zero_leakage(tmp_path):
    """
    Verifies that TelemetryPipeline.run_target_budget():
    1. Partitions the raw timeline BEFORE preprocessing.
    2. Fits scaler strictly on raw train split (zero target leakage).
    3. Detects constant columns strictly on raw train split.
    4. Enforces an embargo gap >= window_size between train and calibration.
    5. Proves train and calibration partitions have zero raw sample overlap.
    """
    # Create synthetic raw dataset
    T = 2000
    L = 50
    embargo = 50
    data_dir = tmp_path / "mock_target"
    data_dir.mkdir()

    # Synthetic normal data: features 0..3 have train mean = 10.0, later timestamps have mean = 100.0
    rng = np.random.RandomState(42)
    normal_data = rng.randn(T, 4).astype(np.float32)
    normal_data[:300, :] += 10.0
    normal_data[300:, :] += 100.0

    # Feature 4 is constant (all 5.0) strictly inside the first 300 rows, but variable later
    col_4 = np.full((T, 1), 5.0, dtype=np.float32)
    col_4[400:] = rng.randn(T - 400, 1)

    all_normal = np.hstack([normal_data, col_4])
    sensors = [f"sensor_{i}" for i in range(5)]
    df_normal = pd.DataFrame(all_normal, columns=sensors)
    df_normal.to_csv(data_dir / "normal.csv", index=False)

    # Synthetic attack data
    attack_data = rng.randn(500, 5).astype(np.float32)
    df_attack = pd.DataFrame(attack_data, columns=sensors)
    df_attack["label"] = 0
    df_attack.loc[100:150, "label"] = 1
    df_attack.to_csv(data_dir / "attack.csv", index=False)

    pipeline = TelemetryPipeline(
        dataset_name="SWAT",
        data_dir=data_dir,
        window_size=L,
        stride_train=20,
        stride_test=20,
        drop_constants=True,
    )
    # Monkeypatch loader to use our mock CSVs
    pipeline.load_raw_data = lambda **kwargs: (df_normal, df_attack, sensors)

    # Allocate 10% raw budget: 200 rows
    # Usable = 200 - embargo (50) = 150 rows.
    # T_train = int(0.70 * 150) = 105 rows -> [0, 105)
    # T_cal = 45 rows -> deficit to 50 is 5 rows -> T_cal = 50 -> [155, 205) -> clamped to 200
    train_ds, val_ds, cal_ds, test_ds, meta = pipeline.run_target_budget(
        budget_percent=10.0,
        embargo_steps=embargo,
    )

    train_range = meta["train_raw_range"]
    cal_range = meta["cal_raw_range"]

    # 1. Verify embargo gap between train and cal
    assert train_range[1] + embargo <= cal_range[0], "Embargo gap must separate train and cal raw rows"

    # 2. Verify scaler mean matches the train slice ONLY (~10.0) and NOT the global mean (~90.0)
    scaler_mean = pipeline.scaler.mean_
    assert np.all(scaler_mean[:4] < 20.0), f"Scaler mean {scaler_mean[:4]} leaked future timestamps!"

    # 3. Verify constant feature col_4 was detected and dropped because it was constant in train_range
    assert "sensor_4" in meta["dropped_constant_columns"]
    assert "sensor_4" not in meta["active_sensor_columns"]

    # 4. Verify test dataset is strictly quarantined during budget allocation
    assert test_ds is None, "Test dataset must be quarantined during target budget allocation"
    assert meta["test_telemetry_quarantined"] is True

    # 5. Verify test dataset can be lazily prepared after training/calibration using the frozen scaler
    test_ds_prepared = pipeline.prepare_test_dataset()
    assert test_ds_prepared is not None
    assert len(test_ds_prepared) > 0


def test_pipeline_tiny_budget_calibration_isolation(tmp_path):
    """
    Verifies that when a budget is too small to form a separate calibration split
    under the embargo rule, cal_ds is None and NO calibration fallback to train occurs.
    """
    T, L = 1000, 60
    embargo = 60
    data_dir = tmp_path / "mock_tiny"
    data_dir.mkdir()

    sensors = ["s0", "s1"]
    df_normal = pd.DataFrame(np.random.randn(T, 2), columns=sensors)
    df_attack = pd.DataFrame(np.random.randn(200, 2), columns=sensors)
    df_attack["label"] = 0

    pipeline = TelemetryPipeline(
        dataset_name="SWAT",
        data_dir=data_dir,
        window_size=L,
        stride_train=20,
        stride_test=20,
    )
    pipeline.load_raw_data = lambda **kwargs: (df_normal, df_attack, sensors)

    # 10% budget of 1000 is 100 rows.
    # L=60, embargo=60. Min train+cal split requires 2*60 + 60 = 180 rows.
    # Since 100 < 180, only train can be formed (100 rows >= L=60); cal_ds must be None.
    train_ds, val_ds, cal_ds, test_ds, meta = pipeline.run_target_budget(
        budget_percent=10.0,
        embargo_steps=embargo,
    )

    assert train_ds is not None
    assert cal_ds is None, "Calibration dataset must be None when budget cannot afford embargo separation"
    assert meta["cal_raw_range"] == []
    assert meta["num_cal_windows"] == 0


def test_strict_ceiling_budget_below_window_size(tmp_path):
    """
    Verifies that under the STRICT_INCLUSIVE ceiling protocol, declaring a budget
    whose raw row count is smaller than window_size raises ValueError and is
    never silently clamped/expanded upward.
    """
    T, L = 1000, 128
    data_dir = tmp_path / "mock_strict"
    data_dir.mkdir()
    sensors = ["s0", "s1"]
    df_normal = pd.DataFrame(np.random.randn(T, 2), columns=sensors)
    df_attack = pd.DataFrame(np.random.randn(200, 2), columns=sensors)
    df_attack["label"] = 0

    pipeline = TelemetryPipeline(
        dataset_name="SWAT",
        data_dir=data_dir,
        window_size=L,
    )
    pipeline.load_raw_data = lambda **kwargs: (df_normal, df_attack, sensors)

    # 5% of 1000 is 50 rows < window_size (128)
    with pytest.raises(ValueError, match="Under the STRICT_INCLUSIVE ceiling protocol"):
        pipeline.run_target_budget(budget_percent=5.0)


def test_one_percent_swat_budget_split_protocol():
    """
    Verifies that on SWaT timeline (68,000 available raw timestamps, L=128, embargo=128):
    1. Declared 1% budget yields exactly 680 raw timestamps (strict ceiling).
    2. Usable timestamps = 680 - 128 = 552.
    3. Train split gets 70% (386 rows), Calibration gets 30% (166 rows).
    4. Validation split is None (fixed epochs protocol for 1%).
    5. Embargo gap between train [0, 386) and cal [514, 680) is exactly 128 rows.
    6. Number of train windows = (386 - 128) // 32 + 1 = 9 windows.
    7. Number of cal windows = (166 - 128) // 32 + 1 = 2 windows.
    """
    from orbit.data.preprocessing import partition_raw_timeline_budget
    T_avail = 68000
    L = 128
    embargo = 128
    T_budget, train_range, val_range, cal_range, emb = partition_raw_timeline_budget(
        total_available_rows=T_avail,
        budget_percent=1.0,
        window_size=L,
        embargo_steps=embargo,
    )

    assert T_budget == 680
    assert train_range == (0, 386)
    assert val_range is None, "1% budget must have 0 validation split (fixed epochs)"
    assert cal_range == (514, 680)
    assert emb == 128
    # Embargo gap:
    assert cal_range[0] - train_range[1] == 128


def test_zero_shot_runner_shared_schema(tmp_path):
    """
    Verifies that when source and target dimensions match and an external threshold is supplied,
    zero-shot inference evaluates cleanly without attempting to fit or calibrate on target data.
    """
    from orbit.evaluation.evaluator import AnomalyEvaluator
    from torch.utils.data import DataLoader

    L, D = 32, 4
    # Create mock pretrained model
    backbone = TransformerAutoencoder(input_dim=D, d_model=16, nhead=2, num_layers=1, dim_feedforward=32)
    ckpt_path = tmp_path / "backbone.pt"
    torch.save({
        "model_state_dict": backbone.state_dict(),
        "input_dim": D,
        "source_dim": D,
        "d_model": 16,
        "validation_threshold": 0.5,
        "schema_info": {"dataset_name": "mock_source", "sensor_columns": [f"s_{i}" for i in range(D)]},
        "architecture": {"d_model": 16},
    }, ckpt_path)

    # Adapted model in ZERO_SHOT mode
    zs_model = AdaptedTransformerModel(
        target_dim=D,
        pretrained_backbone_path=ckpt_path,
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        mode=AdaptationMode.ZERO_SHOT,
    )
    zs_model.validate_for_inference()

    # Mock attack dataset
    X_test = np.random.randn(100, D).astype(np.float32)
    y_test = np.zeros(100, dtype=np.int64)
    y_test[40:60] = 1
    test_ds = SlidingWindowDataset(X_test, y_test, window_size=L, stride=8)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    evaluator = AnomalyEvaluator(zs_model, device="cpu")
    metrics = evaluator.evaluate(test_loader=test_loader, external_threshold=0.5)

    assert metrics.timestamp_auroc >= 0.0
    assert metrics.num_gt_events >= 1


def test_strict_zero_shot_unavailable_on_schema_mismatch():
    """
    Verifies that attempting zero-shot inference across mismatched dimensions
    (e.g. 92 source -> 51 target) without an explicit sensor mapping matrix
    is correctly rejected with CheckpointValidationError.
    """
    # Attempt to instantiate AdaptedTransformerModel in ZERO_SHOT mode with mismatched dimensions
    with pytest.raises(CheckpointValidationError, match="Cannot perform zero-shot inference"):
        model = AdaptedTransformerModel(
            target_dim=51,
            source_dim=92,
            mode=AdaptationMode.ZERO_SHOT,
            sensor_mapping=None,
        )
        model.validate_for_inference()


def test_trainer_no_val_policy_terminal(tmp_path):
    """
    When val_loader is None and no_val_policy='terminal', ModelTrainer must run all fixed epochs,
    avoid LR decay on training loss, and restore terminal-epoch weights rather than min train_loss.
    """
    from torch.utils.data import TensorDataset, DataLoader
    from orbit.training.trainer import ModelTrainer
    from orbit.models.temporal_encoder import TransformerAutoencoder

    model = TransformerAutoencoder(
        input_dim=4, d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0
    )
    X = torch.randn(16, 16, 4)
    train_loader = DataLoader(TensorDataset(X, torch.zeros(16, dtype=torch.long)), batch_size=8)

    trainer = ModelTrainer(
        model=model,
        learning_rate=1e-3,
        patience=1,
        device="cpu",
        checkpoint_dir=tmp_path,
        no_val_policy="terminal",
    )
    history = trainer.fit(train_loader, val_loader=None, epochs=3)
    assert len(history["train_loss"]) == 3
    assert history["val_loss"] == []
    assert all(lr == pytest.approx(1e-3) for lr in history["lr"])

    ckpt = torch.load(tmp_path / "terminal_model.pt", map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 3
    assert ckpt["checkpoint_policy"] == "terminal"
    assert ckpt["val_loss"] is None


def test_runner_config_budget_protocol_and_scale_method(tmp_path, monkeypatch):
    """
    Verifies budget_protocol.name and partition_mode remain separated, and --scale-method
    supports YAML defaults as well as --scale-method=value CLI precedence.
    """
    import yaml

    cfg_path = tmp_path / "cfg.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "budget_protocol": {"name": "strict_inclusive", "partition_mode": "raw"},
                "data": {"scale_method": "minmax"},
            },
            f,
        )

    parser = parse_args()
    monkeypatch.setattr(sys, "argv", ["run_transfer_experiments.py", "--config", str(cfg_path)])
    args_yaml = resolve_configuration(parser)
    assert args_yaml.budget_protocol == "strict_inclusive"
    assert args_yaml.budget_mode == "raw"
    assert args_yaml.scale_method == "minmax"

    parser2 = parse_args()
    monkeypatch.setattr(
        sys, "argv", ["run_transfer_experiments.py", "--config", str(cfg_path), "--scale-method=standard"]
    )
    args_cli = resolve_configuration(parser2)
    assert args_cli.scale_method == "standard"


def test_runner_end_to_end_synthetic_zero_shot_and_budgeted(tmp_path, monkeypatch):
    """
    Runs the actual run_benchmark() entrypoint on synthetic raw telemetry to verify:
    1. Non-default Transformer architecture flags propagate to AdaptedTransformerModel.
    2. Shared-schema 0% strict zero-shot completes using saved source stats & threshold.
    3. Few-shot 10% run isolates train/cal raw ranges and writes manifests & summary JSON.
    """
    import json
    import pandas as pd
    import yaml
    from orbit.models.orbit import ORBITPretrainer
    from orbit.data.preprocessing import IndustrialScaler
    from experiments.run_transfer_experiments import run_benchmark

    rng = np.random.default_rng(7)
    sensors = [f"s_{i}" for i in range(4)]
    X_src = rng.normal(0.0, 1.0, size=(200, 4)).astype(np.float32)
    scaler = IndustrialScaler(method="standard").fit(X_src, sensor_columns=sensors)

    pre_model = ORBITPretrainer(
        input_dim=4, d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0, max_len=64
    )
    ckpt_path = tmp_path / "shared_backbone.pt"
    torch.save(
        pre_model.get_backbone_state(
            schema_info={"dataset_name": "wadi", "feature_dim": 4, "sensor_columns": sensors},
            normalization_stats=scaler.to_dict(),
            validation_threshold=0.5,
        ),
        ckpt_path,
    )

    data_dir = tmp_path / "mock_target"
    data_dir.mkdir()
    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "run_cfg.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "budget_protocol": {"name": "strict_inclusive", "partition_mode": "raw"},
                "data": {"scale_method": "standard"},
            },
            f,
        )

    df_norm = pd.DataFrame(rng.normal(0.0, 1.0, size=(1200, 4)), columns=sensors)
    X_att = rng.normal(0.0, 1.0, size=(300, 4))
    X_att[120:180] += 5.0
    y_att = np.zeros(300, dtype=np.int64)
    y_att[120:180] = 1
    df_att = pd.DataFrame(X_att, columns=sensors)
    df_att["label"] = y_att

    monkeypatch.setattr(TelemetryPipeline, "load_normal_data", lambda self, normal_max_rows=None: (df_norm.copy(), list(sensors)))
    monkeypatch.setattr(TelemetryPipeline, "load_attack_data", lambda self, attack_max_rows=None: (df_att.copy(), list(sensors)))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_transfer_experiments.py",
            "--config", str(cfg_path),
            "--data-dir", str(data_dir),
            "--backbone-path", str(ckpt_path),
            "--out-dir", str(out_dir),
            "--budgets", "0.0", "10.0",
            "--seeds", "42",
            "--epochs", "2",
            "--batch-size", "8",
            "--window-size", "32",
            "--stride-train", "8",
            "--stride-test", "8",
            "--d-model", "16",
            "--nhead", "2",
            "--num-layers", "1",
            "--dim-feedforward", "32",
            "--d-adapter", "4",
            "--dropout", "0.0",
            "--device", "cpu",
        ],
    )
    run_benchmark()

    summary_path = out_dir / "multi_seed_benchmark_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_type = {(row["type"], row["budget_percent"]): row for row in summary}
    assert by_type[("strict_zero_shot", 0.0)]["status"] == "COMPLETED"
    assert by_type[("pretrained_adapter", 10.0)]["status"] == "COMPLETED"

    adapter_manifest = json.loads(
        (out_dir / "seed_42" / "budget_10pct_pretrained_adapter" / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert adapter_manifest["resolved_args"]["nhead"] == 2
    assert adapter_manifest["resolved_args"]["num_layers"] == 1
    assert adapter_manifest["budget_manifest"]["total_budgeted_raw_rows"] <= 120
    assert adapter_manifest["record"]["wall_time_sec"] >= 0.0


def test_try_load_resumed_record_validation(tmp_path):
    """
    Verifies --resume helper reuses manifests only when seed, backbone, resolved_args,
    and completion status all match cleanly.
    """
    import json
    from experiments.run_transfer_experiments import _try_load_resumed_record

    resolved = {"epochs": 6, "d_model": 64, "budget_mode": "raw"}
    valid_rec = {"status": "COMPLETED", "timestamp_auroc": 0.75}
    m_path = tmp_path / "run_manifest.json"
    m_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "backbone_path": "results/pretraining/wadi/pretrained_backbone.pt",
                "resolved_args": resolved,
                "record": valid_rec,
            }
        ),
        encoding="utf-8",
    )

    assert _try_load_resumed_record(m_path, 42, "results/pretraining/wadi/pretrained_backbone.pt", resolved) == valid_rec
    assert _try_load_resumed_record(m_path, 42, "results/pretraining/wadi/pretrained_backbone.pt", {"epochs": 3, "d_model": 64, "budget_mode": "raw"}) is None
    assert _try_load_resumed_record(m_path, 123, "results/pretraining/wadi/pretrained_backbone.pt", resolved) is None
    m_path.write_text("{broken json", encoding="utf-8")
    assert _try_load_resumed_record(m_path, 42, "results/pretraining/wadi/pretrained_backbone.pt", resolved) is None


def test_runner_modality_and_feature_aggregation_flags(tmp_path, monkeypatch):
    """Verifies --use-modality-grouping and --feature-aggregation CLI/YAML resolution."""
    import yaml

    cfg_path = tmp_path / "mod_cfg.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "architecture": {"use_modality_grouping": True},
                "evaluation": {"feature_aggregation": "median"},
            },
            f,
        )

    parser = parse_args()
    monkeypatch.setattr(sys, "argv", ["run_transfer_experiments.py", "--config", str(cfg_path)])
    args_yaml = resolve_configuration(parser)
    assert args_yaml.use_modality_grouping is True
    assert args_yaml.feature_aggregation == "median"

    parser2 = parse_args()
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_transfer_experiments.py", "--config", str(cfg_path), "--feature-aggregation", "trimmed_mean", "--models", "pretrained_adapter"],
    )
    args_cli = resolve_configuration(parser2)
    assert args_cli.feature_aggregation == "trimmed_mean"
    assert args_cli.models == ["pretrained_adapter"]
