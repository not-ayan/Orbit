"""
Comprehensive Cross-Domain Transfer & Few-Shot Adaptation Benchmark for ORBIT.

Tests the Central Research Question of ORBIT:
"Can self-supervised pretraining improve anomaly detection when a multivariate
time-series model adapts to a previously unseen industrial system using only a
small amount of target-domain data?"

Protocol Guarantees:
1. Multi-Seed Replication: Computes mean +/- std across independent seeds.
2. Honest Raw-Timeline Budget Accounting: The declared budget (e.g. 1%, 5%, 10%)
   restricts continuous raw normal timestamps BEFORE any preprocessing.
3. Zero Preprocessing Leakage: Constant-feature detection, median imputation, and
   scaler fitting run EXCLUSIVELY on the allocated raw training partition.
4. Physical Embargo Separation: Gaps of >= window_size timestamps strictly separate
   train, validation, and calibration raw intervals.
5. Calibration Isolation: Calibration NEVER reuses training data. If a budget cannot
   form an independent calibration split, calibration is marked UNAVAILABLE.
6. Separate Zero-Shot Protocol: 0% across heterogeneous dimensions without mapping
   is recorded transparently as UNAVAILABLE.
7. Timestamp-Level Resolution: Reconstructs continuous 1D timeline scores from sliding windows.
8. Globally Optimal Event Matching: Enforces Kuhn-Munkres maximum-cardinality bipartite matching.
9. Zero Test Leakage: Threshold is calibrated strictly on normal calibration data; test labels
   are accessed only once during final scoring.
"""

import argparse
from pathlib import Path
import sys
import json
import math
import time
from typing import Dict, List, Any, Optional, Set
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from orbit.config import (
    resolve_dataset_dir,
    validate_checkpoint_for_transfer,
    load_yaml_config,
)
from orbit.data.pipeline import TelemetryPipeline
from orbit.data.preprocessing import IndustrialScaler
from orbit.models.lstm_autoencoder import LSTMAutoencoder
from orbit.models.temporal_encoder import TransformerAutoencoder
from orbit.models.checkpoint import CheckpointValidationError
from orbit.adaptation.adapter import AdaptationMode, AdaptedTransformerModel
from orbit.training.trainer import ModelTrainer, set_seed
from orbit.evaluation.evaluator import AnomalyEvaluator


def parse_args():
    parser = argparse.ArgumentParser(description="ORBIT Few-Shot Adaptation Benchmark")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML configuration")
    parser.add_argument("--source-dataset", type=str, default="wadi")
    parser.add_argument("--target-dataset", type=str, default="swat")
    parser.add_argument("--data-dir", type=str, default=None, help="Explicit target dataset directory")
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.0, 1.0, 5.0, 10.0, 100.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=5, help="Adaptation epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adaptation learning rate")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda", "auto"], help="Hardware device")

    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--d-adapter", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use-modality-grouping", action="store_true", help="Use physical modality-grouped sensor projections for AdaptedTransformerModel")

    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--stride-train", type=int, default=32)
    parser.add_argument("--stride-test", type=int, default=32)
    parser.add_argument("--aggregation", type=str, default="mean", choices=["mean", "max"])
    parser.add_argument("--feature-aggregation", type=str, default="mean", choices=["mean", "median", "trimmed_mean"])
    parser.add_argument("--matching-rule", type=str, default="overlap", choices=["overlap", "iou"])
    parser.add_argument("--matching-strategy", type=str, default="optimal", choices=["optimal", "greedy"])
    parser.add_argument("--threshold-method", type=str, default="percentile", choices=["percentile", "mean_std", "mad", "max"])
    parser.add_argument("--percentile", type=float, default=99.0)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=["lstm_autoencoder", "scratch_transformer", "pretrained_adapter", "pretrained_finetune"],
        help="Optional subset of model types to run (default: all benchmark models).",
    )

    parser.add_argument("--budget-mode", type=str, default="raw", choices=["raw", "window"])
    parser.add_argument("--scale-method", type=str, default="standard", choices=["standard", "minmax"])
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--embargo-steps", type=int, default=None)

    parser.add_argument("--backbone-path", type=str, default="results/pretraining/wadi/pretrained_backbone.pt")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching completed run_manifest.json records in out-dir for interrupted multi-seed runs.",
    )
    return parser


def resolve_configuration(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """
    Resolves CLI and YAML configuration with strict explicit-CLI precedence:
    If a parameter was explicitly provided on the CLI, it overrides YAML.
    If a parameter was omitted from the CLI, the YAML value takes precedence.
    """
    args = parser.parse_args()
    args.budget_protocol = "strict_inclusive"

    # Track which CLI options were explicitly provided by the user (supports --opt val and --opt=val)
    cli_provided: Set[str] = set()
    argv_tokens = sys.argv[1:]
    for action in parser._actions:
        for opt in action.option_strings:
            if any(tok == opt or tok.startswith(opt + "=") for tok in argv_tokens):
                cli_provided.add(action.dest)
                break

    if args.config:
        cfg = load_yaml_config(args.config)

        exp_cfg = cfg.get("experiment", {})
        if "source_dataset" not in cli_provided and "source_dataset" in exp_cfg:
            args.source_dataset = exp_cfg["source_dataset"]
        if "target_dataset" not in cli_provided and "target_dataset" in exp_cfg:
            args.target_dataset = exp_cfg["target_dataset"]
        if "seeds" not in cli_provided and "seeds" in exp_cfg:
            args.seeds = exp_cfg["seeds"]
        if "budgets" not in cli_provided and "budgets" in exp_cfg:
            args.budgets = exp_cfg["budgets"]

        train_cfg = cfg.get("training", {})
        if "epochs" not in cli_provided and "epochs" in train_cfg:
            args.epochs = train_cfg["epochs"]
        if "batch_size" not in cli_provided and "batch_size" in train_cfg:
            args.batch_size = train_cfg["batch_size"]
        if "lr" not in cli_provided and "lr" in train_cfg:
            args.lr = train_cfg["lr"]
        if "patience" not in cli_provided and "patience" in train_cfg:
            args.patience = train_cfg["patience"]

        arch_cfg = cfg.get("architecture", {})
        if "d_model" not in cli_provided and "d_model" in arch_cfg:
            args.d_model = arch_cfg["d_model"]
        if "nhead" not in cli_provided and "nhead" in arch_cfg:
            args.nhead = arch_cfg["nhead"]
        if "num_layers" not in cli_provided and "num_layers" in arch_cfg:
            args.num_layers = arch_cfg["num_layers"]
        if "dim_feedforward" not in cli_provided and "dim_feedforward" in arch_cfg:
            args.dim_feedforward = arch_cfg["dim_feedforward"]
        if "d_adapter" not in cli_provided and "d_adapter" in arch_cfg:
            args.d_adapter = arch_cfg["d_adapter"]
        if "dropout" not in cli_provided and "dropout" in arch_cfg:
            args.dropout = arch_cfg["dropout"]
        if "use_modality_grouping" not in cli_provided and "use_modality_grouping" in arch_cfg:
            args.use_modality_grouping = bool(arch_cfg["use_modality_grouping"])

        eval_cfg = cfg.get("evaluation", {})
        if "window_size" not in cli_provided and "window_size" in eval_cfg:
            args.window_size = eval_cfg["window_size"]
        if "stride_train" not in cli_provided and "stride_train" in eval_cfg:
            args.stride_train = eval_cfg["stride_train"]
        if "stride_test" not in cli_provided and "stride_test" in eval_cfg:
            args.stride_test = eval_cfg["stride_test"]
        if "matching_rule" not in cli_provided and "matching_rule" in eval_cfg:
            args.matching_rule = eval_cfg["matching_rule"]
        if "matching_strategy" not in cli_provided and "matching_strategy" in eval_cfg:
            args.matching_strategy = eval_cfg["matching_strategy"]
        if "aggregation" not in cli_provided and "aggregation" in eval_cfg:
            args.aggregation = eval_cfg["aggregation"]
        if "feature_aggregation" not in cli_provided and "feature_aggregation" in eval_cfg:
            args.feature_aggregation = eval_cfg["feature_aggregation"]
        if "threshold_method" not in cli_provided and "threshold_method" in eval_cfg:
            args.threshold_method = eval_cfg["threshold_method"]
        if "percentile" not in cli_provided and "percentile" in eval_cfg:
            args.percentile = eval_cfg["percentile"]

        proto_cfg = cfg.get("budget_protocol", {})
        if "name" in proto_cfg:
            args.budget_protocol = proto_cfg["name"]
        part_mode = proto_cfg.get("partition_mode")
        if "budget_mode" not in cli_provided and part_mode:
            if part_mode not in ("raw", "window"):
                raise ValueError(f"Unsupported YAML budget_protocol.partition_mode: '{part_mode}'. Expected 'raw' or 'window'.")
            args.budget_mode = part_mode
        if "train_ratio" not in cli_provided and "train_ratio" in proto_cfg:
            args.train_ratio = proto_cfg["train_ratio"]
        if "val_ratio" not in cli_provided and "val_ratio" in proto_cfg:
            args.val_ratio = proto_cfg["val_ratio"]
        if "embargo_steps" not in cli_provided and "embargo_steps" in proto_cfg:
            args.embargo_steps = proto_cfg["embargo_steps"]

        data_cfg = cfg.get("data", {}) or cfg.get("preprocessing", {})
        if "scale_method" not in cli_provided and "scale_method" in data_cfg:
            args.scale_method = data_cfg["scale_method"]

        paths_cfg = cfg.get("paths", {})
        if "backbone_path" not in cli_provided and "backbone_checkpoint" in paths_cfg:
            args.backbone_path = paths_cfg["backbone_checkpoint"]
        if "out_dir" not in cli_provided and "output_root" in paths_cfg:
            args.out_dir = str(Path(paths_cfg["output_root"]) / f"{args.source_dataset}_to_{args.target_dataset}")

    # Validate budget values: must be in [0.0, 100.0] percent
    for b in args.budgets:
        if b < 0.0 or b > 100.0:
            raise ValueError(f"Budgets must be within [0.0, 100.0] percent, got {b}")
        if 0.0 < b < 0.1:
            raise ValueError(
                f"Budget {b} appears to be a fraction instead of a percentage. "
                f"ORBIT budgets must be given as percentages (e.g., 1.0 for 1%, 5.0 for 5%). "
                f"Did you mean {b * 100.0}%?"
            )

    return args


def _extract_backbone_source_dim(backbone_ckpt: Any) -> Optional[int]:
    """Resolves source feature dimension across current and legacy checkpoint schemas."""
    if not isinstance(backbone_ckpt, dict):
        return None
    if backbone_ckpt.get("source_dim") is not None:
        return int(backbone_ckpt["source_dim"])
    schema_dim = backbone_ckpt.get("schema_info", {}).get("feature_dim")
    if schema_dim is not None:
        return int(schema_dim)
    arch_dim = backbone_ckpt.get("architecture", {}).get("source_dim")
    if arch_dim is not None:
        return int(arch_dim)
    state = backbone_ckpt.get("state_dict") or backbone_ckpt.get("model_state_dict") or backbone_ckpt
    if isinstance(state, dict):
        if isinstance(state.get("input_projection"), dict):
            w = state["input_projection"].get("proj.0.weight")
            if w is not None:
                return int(w.shape[1])
        w = state.get("input_projection.proj.0.weight")
        if w is not None:
            return int(w.shape[1])
    return None


def _save_zero_shot_manifest(
    seed_dir: Path,
    seed: int,
    device_str: str,
    backbone_path: str,
    record: Dict[str, Any],
    source_sensor_columns: Optional[List[str]],
    target_sensor_columns: List[str],
) -> None:
    zs_dir = seed_dir / "budget_0pct_strict_zero_shot"
    zs_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "orbit_version": "2.0.0",
        "seed": seed,
        "device": device_str,
        "backbone_path": str(backbone_path),
        "source_sensor_columns": source_sensor_columns,
        "target_sensor_columns": target_sensor_columns,
        "record": record,
    }
    with open(zs_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _build_resolved_args_dict(args: argparse.Namespace) -> Dict[str, Any]:
    """Serializes resolved run parameters for manifest recording and resume verification."""
    return {
        "source_dataset": args.source_dataset,
        "target_dataset": args.target_dataset,
        "budget_protocol": args.budget_protocol,
        "budget_mode": args.budget_mode,
        "scale_method": args.scale_method,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward,
        "d_adapter": args.d_adapter,
        "dropout": args.dropout,
        "use_modality_grouping": getattr(args, "use_modality_grouping", False),
        "window_size": args.window_size,
        "stride_train": args.stride_train,
        "stride_test": args.stride_test,
        "aggregation": args.aggregation,
        "feature_aggregation": getattr(args, "feature_aggregation", "mean"),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,
        "matching_strategy": args.matching_strategy,
        "matching_rule": args.matching_rule,
        "threshold_method": args.threshold_method,
        "percentile": args.percentile,
    }


def _build_configs_for_budget(budget: float) -> List[Dict[str, Any]]:
    configs_to_test: List[Dict[str, Any]] = [
        {
            "name": f"LSTM Autoencoder ({budget}%)",
            "type": "lstm_autoencoder",
            "mode": None,
        },
        {
            "name": f"Scratch Transformer ({budget}%)",
            "type": "scratch_transformer",
            "mode": None,
        },
        {
            "name": f"Pretrained + Adapter ({budget}%)",
            "type": "pretrained_adapter",
            "mode": AdaptationMode.ADAPTER,
        },
    ]
    if budget in [1.0, 5.0, 10.0, 100.0]:
        configs_to_test.append(
            {
                "name": f"Pretrained + Full Fine-Tune ({budget}%)",
                "type": "pretrained_finetune",
                "mode": AdaptationMode.FULL_FINETUNE,
            }
        )
    return configs_to_test


def _try_load_resumed_record(
    manifest_path: Path,
    seed: int,
    expected_backbone_path: str,
    expected_resolved_args: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Loads a verified completed record from run_manifest.json if configuration matches."""
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("seed") != seed or data.get("backbone_path") != str(expected_backbone_path):
        return None
    if expected_resolved_args is not None and data.get("resolved_args") != expected_resolved_args:
        return None
    rec = data.get("record")
    if not isinstance(rec, dict):
        return None
    if rec.get("status") not in ("COMPLETED", "UNAVAILABLE", "SKIPPED_CALIBRATION_UNAVAILABLE"):
        return None
    return rec


def run_benchmark():
    parser = parse_args()
    args = resolve_configuration(parser)
    resolved_args_dict = _build_resolved_args_dict(args)

    if args.budget_mode != "raw":
        raise ValueError(
            f"Budget mode '{args.budget_mode}' violates the STRICT_INCLUSIVE raw-timeline zero-leakage protocol "
            f"(overlapping windows cannot isolate train/val/cal). Use --budget-mode raw."
        )

    # Resolve hardware device
    if args.device is None or args.device == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = args.device
    device = torch.device(device_str)

    print(f"\n{'='*25} ORBIT TRANSFER BENCHMARK {'='*25}")
    print(f"Source: {args.source_dataset.upper()} -> Target: {args.target_dataset.upper()}")
    print(f"Seeds: {args.seeds}")
    print(f"Budgets: {args.budgets}% | Protocol: {args.budget_protocol} (mode={args.budget_mode})")
    print(f"Device: {device_str.upper()} | Scale Method: {args.scale_method}")
    print(f"Backbone: {args.backbone_path}")
    print(f"Architecture: d_model={args.d_model}, nhead={args.nhead}, layers={args.num_layers}, ff={args.dim_feedforward}, adapter={args.d_adapter}")
    print(f"Window Size: {args.window_size} | Stride Train: {args.stride_train} | Stride Test: {args.stride_test}")
    print(f"Matching: {args.matching_strategy} ({args.matching_rule})")

    # Validate dataset directory and backbone checkpoint
    target_data_dir = resolve_dataset_dir(args.target_dataset, custom_dir=args.data_dir)
    validate_checkpoint_for_transfer(
        checkpoint_path=args.backbone_path,
        expected_source_dataset=args.source_dataset,
        expected_d_model=args.d_model,
    )

    out_root = Path(args.out_dir or f"results/transfer_experiments/{args.source_dataset}_to_{args.target_dataset}")
    out_root.mkdir(parents=True, exist_ok=True)

    # Initialize TelemetryPipeline without pre-fitting scalers or dropping columns
    pipeline = TelemetryPipeline(
        dataset_name=args.target_dataset,
        data_dir=target_data_dir,
        window_size=args.window_size,
        stride_train=args.stride_train,
        stride_test=args.stride_test,
        scale_method=args.scale_method,
        drop_constants=True,
        batch_size=args.batch_size,
    )

    all_seed_runs: List[Dict[str, Any]] = []

    # Iterate across random seeds
    for seed in args.seeds:
        set_seed(seed)
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'-'*65}")
        print(f">>> EXECUTING BENCHMARK RUN: SEED {seed}")

        for budget in args.budgets:
            print(f"\n  [Seed {seed}] Evaluating Budget: {budget}%")

            # Dedicated 0% Strict Zero-Shot Protocol Check
            if budget == 0.0:
                if args.resume:
                    zs_manifest_path = seed_dir / "budget_0pct_strict_zero_shot" / "run_manifest.json"
                    resumed_zs = _try_load_resumed_record(
                        zs_manifest_path,
                        seed=seed,
                        expected_backbone_path=args.backbone_path,
                        expected_resolved_args=None,
                    )
                    if resumed_zs is not None:
                        print("    [Resume] Reusing completed 0% zero-shot manifest.")
                        all_seed_runs.append(resumed_zs)
                        continue

                print("    Executing Strict Zero-Shot Protocol (0% target data)...")
                t_zs_start = time.perf_counter()
                backbone_ckpt = torch.load(args.backbone_path, map_location="cpu", weights_only=False)
                source_dim = _extract_backbone_source_dim(backbone_ckpt)
                source_sensor_columns = (
                    backbone_ckpt.get("schema_info", {}).get("sensor_columns")
                    if isinstance(backbone_ckpt, dict)
                    else None
                )

                # Pre-inspect raw target telemetry sensors without fitting scalers
                _, initial_sensors = pipeline.load_normal_data()
                target_sensors = list(initial_sensors)
                target_dim = len(target_sensors)

                if source_dim is None:
                    record = {
                        "seed": seed,
                        "name": "Strict Zero-Shot (0%)",
                        "type": "strict_zero_shot",
                        "budget_percent": 0.0,
                        "status": "UNAVAILABLE",
                        "reason": (
                            "Backbone checkpoint omits source_dim, schema_info, and source input projection weights; "
                            "strict zero-shot compatibility cannot be verified."
                        ),
                        "trainable_params": 0,
                        "trainable_percent": 0.0,
                        "wall_time_sec": round(time.perf_counter() - t_zs_start, 4),
                    }
                    print(f"    [Zero-Shot Info] {record['reason']}")
                    _save_zero_shot_manifest(seed_dir, seed, device_str, args.backbone_path, record, source_sensor_columns, target_sensors)
                    all_seed_runs.append(record)
                    continue

                if source_dim != target_dim:
                    record = {
                        "seed": seed,
                        "name": "Strict Zero-Shot (0%)",
                        "type": "strict_zero_shot",
                        "budget_percent": 0.0,
                        "status": "UNAVAILABLE",
                        "reason": (
                            f"Zero-shot transfer across heterogeneous schemas without an engineered sensor mapping "
                            f"is mathematically undefined (source: {source_dim} sensors -> target: {target_dim} sensors). "
                            f"Frozen randomly initialized projections are strictly rejected by protocol."
                        ),
                        "trainable_params": 0,
                        "trainable_percent": 0.0,
                        "wall_time_sec": round(time.perf_counter() - t_zs_start, 4),
                    }
                    print(f"    [Zero-Shot Info] {record['reason']}")
                    _save_zero_shot_manifest(seed_dir, seed, device_str, args.backbone_path, record, source_sensor_columns, target_sensors)
                    all_seed_runs.append(record)
                    continue

                # If schemas match in dimension, enforce ordered sensor identity and source normalization stats
                try:
                    zs_model = AdaptedTransformerModel(
                        target_dim=target_dim,
                        target_sensor_columns=target_sensors,
                        pretrained_backbone_path=args.backbone_path,
                        d_model=args.d_model,
                        nhead=args.nhead,
                        num_layers=args.num_layers,
                        dim_feedforward=args.dim_feedforward,
                        d_adapter=args.d_adapter,
                        dropout=args.dropout,
                        max_len=max(512, args.window_size),
                        mode=AdaptationMode.ZERO_SHOT,
                    )
                    zs_model.validate_for_inference()
                    external_thresh = backbone_ckpt.get(
                        "validation_threshold",
                        backbone_ckpt.get("extra_state", {}).get("validation_threshold"),
                    )
                    norm_stats = backbone_ckpt.get("normalization_stats")
                    if external_thresh is not None and norm_stats is not None:
                        print("    [Zero-Shot Info] Verified shared schema & source stats. Evaluating zero-shot inference...")
                        pipeline.load_source_preprocessing_state(
                            norm_stats,
                            sensor_columns=list(norm_stats.get("feature_names") or source_sensor_columns or target_sensors),
                            train_medians=backbone_ckpt.get("train_medians") if isinstance(backbone_ckpt.get("train_medians"), dict) else None,
                        )
                        test_ds = pipeline.prepare_test_dataset()
                        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
                        zs_dir = seed_dir / "budget_0pct_strict_zero_shot"
                        zs_dir.mkdir(parents=True, exist_ok=True)
                        evaluator = AnomalyEvaluator(
                            zs_model,
                            device=device_str,
                            aggregation=args.aggregation,
                            matching_rule=args.matching_rule,
                            matching_strategy=args.matching_strategy,
                            feature_aggregation=args.feature_aggregation,
                        )
                        metrics = evaluator.evaluate(
                            test_loader=test_loader,
                            external_threshold=float(external_thresh),
                            output_dir=zs_dir,
                        )
                        record = {
                            "seed": seed,
                            "name": "Strict Zero-Shot (0%)",
                            "type": "strict_zero_shot",
                            "budget_percent": 0.0,
                            "status": "COMPLETED",
                            "num_budgeted_raw_rows": 0,
                            "num_train_windows": 0,
                            "num_cal_windows": 0,
                            "trainable_params": 0,
                            "trainable_percent": 0.0,
                            "timestamp_auroc": metrics.timestamp_auroc,
                            "timestamp_pr_auc": metrics.timestamp_pr_auc,
                            "timestamp_f1": metrics.timestamp_f1,
                            "timestamp_precision": metrics.timestamp_precision,
                            "timestamp_recall": metrics.timestamp_recall,
                            "point_adjusted_f1": metrics.point_adjusted_f1,
                            "point_adjusted_precision": metrics.point_adjusted_precision,
                            "point_adjusted_recall": metrics.point_adjusted_recall,
                            "event_f1": metrics.event_f1,
                            "event_precision": metrics.event_precision,
                            "event_recall": metrics.event_recall,
                            "event_matching_strategy": metrics.event_matching_strategy,
                            "num_detected_events": metrics.num_detected_events,
                            "num_gt_events": metrics.num_gt_events,
                            "covered_timesteps": metrics.covered_timesteps,
                            "wall_time_sec": round(time.perf_counter() - t_zs_start, 4),
                        }
                    else:
                        missing_parts = []
                        if external_thresh is None:
                            missing_parts.append("validation_threshold")
                        if norm_stats is None:
                            missing_parts.append("normalization_stats")
                        record = {
                            "seed": seed,
                            "name": "Strict Zero-Shot (0%)",
                            "type": "strict_zero_shot",
                            "budget_percent": 0.0,
                            "status": "UNAVAILABLE",
                            "reason": (
                                f"Shared schema detected ({target_dim} channels), but backbone checkpoint lacks "
                                f"required source artifact(s) for leak-free 0% inference: {', '.join(missing_parts)}."
                            ),
                            "trainable_params": 0,
                            "trainable_percent": 0.0,
                            "wall_time_sec": round(time.perf_counter() - t_zs_start, 4),
                        }
                    _save_zero_shot_manifest(seed_dir, seed, device_str, args.backbone_path, record, source_sensor_columns, target_sensors)
                    all_seed_runs.append(record)
                    continue
                except CheckpointValidationError as e:
                    print(f"    [Zero-Shot Info] Cannot execute zero-shot: {e}")
                    record = {
                        "seed": seed,
                        "name": "Strict Zero-Shot (0%)",
                        "type": "strict_zero_shot",
                        "budget_percent": 0.0,
                        "status": "UNAVAILABLE",
                        "reason": str(e),
                        "trainable_params": 0,
                        "trainable_percent": 0.0,
                        "wall_time_sec": round(time.perf_counter() - t_zs_start, 4),
                    }
                    _save_zero_shot_manifest(seed_dir, seed, device_str, args.backbone_path, record, source_sensor_columns, target_sensors)
                    all_seed_runs.append(record)
                    continue

            configs_to_test = _build_configs_for_budget(budget)
            if args.models:
                allowed = set(args.models)
                configs_to_test = [c for c in configs_to_test if c["type"] in allowed]
            if args.resume:
                resumed_map = {
                    cfg["type"]: _try_load_resumed_record(
                        seed_dir / f"budget_{budget:g}pct_{cfg['type']}" / "run_manifest.json",
                        seed=seed,
                        expected_backbone_path=args.backbone_path,
                        expected_resolved_args=resolved_args_dict,
                    )
                    for cfg in configs_to_test
                }
                if all(resumed_map[cfg["type"]] is not None for cfg in configs_to_test):
                    print(f"    [Resume] Reusing {len(configs_to_test)} completed manifests for Seed {seed}, Budget {budget}%.")
                    for cfg in configs_to_test:
                        all_seed_runs.append(resumed_map[cfg["type"]])
                    continue
            else:
                resumed_map = {}

            # Few-shot budgets (> 0.0%): Raw-Timeline Partitioning BEFORE Preprocessing
            train_ds, val_ds, cal_ds, _, budget_meta = pipeline.run_target_budget(
                budget_percent=budget,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                embargo_steps=args.embargo_steps,
                prepare_test=False,
            )
            target_dim = budget_meta["num_active_features"]

            print(f"    Raw Budget Rows -> Total: {budget_meta['total_budgeted_raw_rows']} / {budget_meta['total_available_raw_rows']} "
                  f"({budget_meta['exact_raw_fraction']*100:.2f}%) | Active Features: {target_dim}")
            print(f"    Raw Ranges -> Train: {budget_meta['train_raw_range']}, "
                  f"Val: {budget_meta['val_raw_range']}, Cal: {budget_meta['cal_raw_range']} (Embargo: {budget_meta['embargo_steps']})")
            print(f"    Generated Windows -> Train: {budget_meta['num_train_windows']}, "
                  f"Val: {budget_meta['num_val_windows']}, Cal: {budget_meta['num_cal_windows']}, Test: {budget_meta['num_test_windows']}")

            # Create data loaders for budgeted splits
            train_loader = (
                DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True)
                if train_ds and len(train_ds) > 0
                else None
            )
            val_loader = (
                DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False)
                if val_ds and len(val_ds) > 0
                else None
            )
            # Calibration Loader: STRICTLY ISOLATED from training data (NO FALLBACK)
            cal_loader = (
                DataLoader(cal_ds, batch_size=min(args.batch_size, len(cal_ds)), shuffle=False)
                if cal_ds and len(cal_ds) > 0
                else None
            )

            if cal_loader is None:
                print(f"    [Calibration Warning] Budget {budget}% cannot allocate a separate calibration split under embargo; "
                      f"training fallback is strictly prohibited by research protocol.")

            for cfg in configs_to_test:
                if args.resume and resumed_map.get(cfg["type"]) is not None:
                    print(f"    [Resume] Reusing completed manifest for {cfg['name']}.")
                    all_seed_runs.append(resumed_map[cfg["type"]])
                    continue

                t_run_start = time.perf_counter()
                run_name = cfg["name"]
                run_out_dir = seed_dir / f"budget_{budget:g}pct_{cfg['type']}"
                run_out_dir.mkdir(parents=True, exist_ok=True)

                if cfg["type"] == "lstm_autoencoder":
                    model = LSTMAutoencoder(
                        input_dim=target_dim,
                        hidden_dim=args.d_model,
                        latent_dim=args.d_adapter * 2,
                        num_layers=2,
                        dropout=args.dropout,
                    )
                    param_summary = {
                        "total_parameters": sum(p.numel() for p in model.parameters()),
                        "trainable_parameters": sum(p.numel() for p in model.parameters()),
                        "trainable_percent": 100.0,
                    }
                elif cfg["type"] == "scratch_transformer":
                    model = TransformerAutoencoder(
                        input_dim=target_dim,
                        d_model=args.d_model,
                        nhead=args.nhead,
                        num_layers=args.num_layers,
                        dim_feedforward=args.dim_feedforward,
                        dropout=args.dropout,
                        max_len=max(512, args.window_size),
                    )
                    param_summary = {
                        "total_parameters": sum(p.numel() for p in model.parameters()),
                        "trainable_parameters": sum(p.numel() for p in model.parameters()),
                        "trainable_percent": 100.0,
                    }
                else:
                    model = AdaptedTransformerModel(
                        target_dim=target_dim,
                        target_sensor_columns=budget_meta["active_sensor_columns"],
                        pretrained_backbone_path=args.backbone_path,
                        d_model=args.d_model,
                        nhead=args.nhead,
                        num_layers=args.num_layers,
                        dim_feedforward=args.dim_feedforward,
                        d_adapter=args.d_adapter,
                        dropout=args.dropout,
                        max_len=max(512, args.window_size),
                        mode=cfg["mode"],
                        use_modality_grouping=args.use_modality_grouping,
                    )
                    param_summary = model.get_parameter_summary()

                # Train model on budgeted target data
                if train_loader is not None and param_summary["trainable_parameters"] > 0:
                    trainer = ModelTrainer(
                        model=model,
                        learning_rate=args.lr,
                        patience=args.patience,
                        device=device_str,
                        checkpoint_dir=run_out_dir,
                        no_val_policy="terminal",
                    )
                    trainer.fit(train_loader, val_loader=val_loader, epochs=args.epochs)
                    if hasattr(model, "mark_calibrated"):
                        model.mark_calibrated()

                # Evaluate with timestamp-level resolution and Kuhn-Munkres optimal event matching
                evaluator = AnomalyEvaluator(
                    model,
                    device=device_str,
                    aggregation=args.aggregation,
                    matching_rule=args.matching_rule,
                    matching_strategy=args.matching_strategy,
                    feature_aggregation=args.feature_aggregation,
                )

                if cal_loader is not None:
                    # Procedurally quarantine test dataset: load and transform ONLY after training and calibration
                    test_ds = pipeline.prepare_test_dataset()
                    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
                    metrics = evaluator.evaluate(
                        val_loader=cal_loader,
                        test_loader=test_loader,
                        threshold_method=args.threshold_method,
                        percentile=args.percentile,
                        output_dir=run_out_dir,
                    )
                    record = {
                        "seed": seed,
                        "name": run_name,
                        "type": cfg["type"],
                        "budget_percent": budget,
                        "status": "COMPLETED",
                        "num_budgeted_raw_rows": budget_meta["total_budgeted_raw_rows"],
                        "num_train_windows": budget_meta["num_train_windows"],
                        "num_cal_windows": budget_meta["num_cal_windows"],
                        "trainable_params": param_summary["trainable_parameters"],
                        "trainable_percent": param_summary["trainable_percent"],
                        "timestamp_auroc": metrics.timestamp_auroc,
                        "timestamp_pr_auc": metrics.timestamp_pr_auc,
                        "timestamp_f1": metrics.timestamp_f1,
                        "timestamp_precision": metrics.timestamp_precision,
                        "timestamp_recall": metrics.timestamp_recall,
                        "point_adjusted_f1": metrics.point_adjusted_f1,
                        "point_adjusted_precision": metrics.point_adjusted_precision,
                        "point_adjusted_recall": metrics.point_adjusted_recall,
                        "event_f1": metrics.event_f1,
                        "event_precision": metrics.event_precision,
                        "event_recall": metrics.event_recall,
                        "event_matching_strategy": metrics.event_matching_strategy,
                        "num_detected_events": metrics.num_detected_events,
                        "num_gt_events": metrics.num_gt_events,
                        "covered_timesteps": metrics.covered_timesteps,
                        "wall_time_sec": round(time.perf_counter() - t_run_start, 4),
                    }
                else:
                    record = {
                        "seed": seed,
                        "name": run_name,
                        "type": cfg["type"],
                        "budget_percent": budget,
                        "status": "SKIPPED_CALIBRATION_UNAVAILABLE",
                        "reason": f"Budget {budget}% cannot allocate an independent calibration split without violating embargo; training fallback prohibited.",
                        "trainable_params": param_summary["trainable_parameters"],
                        "trainable_percent": param_summary["trainable_percent"],
                        "wall_time_sec": round(time.perf_counter() - t_run_start, 4),
                    }

                # Save complete run manifest for audit provenance
                run_manifest = {
                    "orbit_version": "2.0.0",
                    "seed": seed,
                    "device": device_str,
                    "backbone_path": str(args.backbone_path),
                    "resolved_args": resolved_args_dict,
                    "model_config": cfg,
                    "budget_manifest": budget_meta,
                    "record": record,
                }
                with open(run_out_dir / "run_manifest.json", "w", encoding="utf-8") as f:
                    json.dump(run_manifest, f, indent=2)

                all_seed_runs.append(record)

    # 3. Compute Aggregate Statistics across seeds
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_seed_runs:
        key = f"{r['type']}_{r['budget_percent']:g}pct"
        grouped.setdefault(key, []).append(r)

    summary_table: List[Dict[str, Any]] = []
    print(f"\n{'='*75}")
    print(f"{'EXPERIMENT CONFIGURATION':<34} | {'AUROC (mean±std)':<18} | {'F1 (mean±std)':<18}")
    print(f"{'-'*75}")

    for key, runs in grouped.items():
        sample = runs[0]
        completed_runs = [r for r in runs if r.get("status") == "COMPLETED"]

        if not completed_runs:
            status_desc = sample.get("status", "UNAVAILABLE")
            summary_entry = {
                "name": sample["name"],
                "type": sample["type"],
                "budget_percent": sample["budget_percent"],
                "status": status_desc,
                "reason": sample.get("reason", "No completed evaluations"),
                "num_seeds": len(runs),
                "per_seed_runs": runs,
            }
            summary_table.append(summary_entry)
            print(f"{sample['name']:<34} | {status_desc:<18} | {'N/A':<18}")
            continue

        aurocs = [r["timestamp_auroc"] for r in completed_runs if r["timestamp_auroc"] is not None]
        f1s = [r["timestamp_f1"] for r in completed_runs if r["timestamp_f1"] is not None]
        pr_aucs = [r["timestamp_pr_auc"] for r in completed_runs if r["timestamp_pr_auc"] is not None]
        ev_f1s = [r["event_f1"] for r in completed_runs if r["event_f1"] is not None]

        summary_entry = {
            "name": sample["name"],
            "type": sample["type"],
            "budget_percent": sample["budget_percent"],
            "status": "COMPLETED",
            "num_seeds": len(completed_runs),
            "num_train_windows": sample.get("num_train_windows", 0),
            "auroc_mean": float(np.mean(aurocs)) if aurocs else None,
            "auroc_std": float(np.std(aurocs)) if aurocs else None,
            "f1_mean": float(np.mean(f1s)) if f1s else None,
            "f1_std": float(np.std(f1s)) if f1s else None,
            "pr_auc_mean": float(np.mean(pr_aucs)) if pr_aucs else None,
            "pr_auc_std": float(np.std(pr_aucs)) if pr_aucs else None,
            "event_f1_mean": float(np.mean(ev_f1s)) if ev_f1s else None,
            "event_f1_std": float(np.std(ev_f1s)) if ev_f1s else None,
            "per_seed_runs": runs,
        }
        summary_table.append(summary_entry)

        auroc_str = f"{np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}" if aurocs else "N/A"
        f1_str = f"{np.mean(f1s):.4f} ± {np.std(f1s):.4f}" if f1s else "N/A"
        print(f"{sample['name']:<34} | {auroc_str:<18} | {f1_str:<18}")

    print(f"{'='*75}")

    summary_path = out_root / "multi_seed_benchmark_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_table, f, indent=2)
    print(f"\nMulti-seed summary saved to: {summary_path}")


if __name__ == "__main__":
    run_benchmark()
