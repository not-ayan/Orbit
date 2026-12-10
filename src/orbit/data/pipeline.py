"""
Unified, zero-leakage industrial time-series data pipeline.
Integrates loading, chronological splitting, train-only scaling, windowing, and artifact persistence.
"""

from collections import OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import math
import threading
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from orbit.data.schema import WADI_A2_SCHEMA, SWAT_A8_SCHEMA
from orbit.data.loading import load_raw_wadi, load_raw_swat
from orbit.data.preprocessing import (
    split_chronological_normal,
    handle_missing_values,
    detect_constant_columns,
    IndustrialScaler,
    partition_raw_timeline_budget,
)
from orbit.data.windowing import SlidingWindowDataset, LabelPolicy


_RAW_CACHE_MAX_ENTRIES = 4
_RAW_TELEMETRY_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[pd.DataFrame, List[str]]]" = OrderedDict()
_RAW_CACHE_LOCK = threading.Lock()


def clear_raw_telemetry_cache() -> None:
    """Clears the process-wide raw telemetry DataFrame cache."""
    with _RAW_CACHE_LOCK:
        _RAW_TELEMETRY_CACHE.clear()


def _dataset_fs_signature(data_dir: Path, dataset_name: str) -> Tuple[Tuple[str, int, int], ...]:
    """Computes a lightweight filesystem signature so raw caches invalidate if source files change."""
    resolved = data_dir.resolve()
    if not resolved.exists():
        return ()

    candidates: List[Path] = []
    if "WADI" in dataset_name:
        for base in (resolved, resolved / "WADI.A2_19 Nov 2019"):
            for fname in ("WADI_14days_new.csv", "WADI_attackdataLABLE.csv"):
                p = base / fname
                if p.exists():
                    candidates.append(p)
    elif "SWAT" in dataset_name:
        candidates = sorted(resolved.glob("**/*.csv"))

    sig: List[Tuple[str, int, int]] = []
    for p in candidates:
        try:
            st = p.stat()
            sig.append((str(p.relative_to(resolved)), st.st_size, st.st_mtime_ns))
        except OSError:
            continue
    return tuple(sig)


def _cache_get(key: Tuple[Any, ...]) -> Optional[Tuple[pd.DataFrame, List[str]]]:
    with _RAW_CACHE_LOCK:
        entry = _RAW_TELEMETRY_CACHE.get(key)
        if entry is None:
            return None
        _RAW_TELEMETRY_CACHE.move_to_end(key)
        df, sensors = entry
        return df.copy(deep=True), list(sensors)


def _cache_put(key: Tuple[Any, ...], df: pd.DataFrame, sensors: List[str]) -> None:
    with _RAW_CACHE_LOCK:
        _RAW_TELEMETRY_CACHE[key] = (df.copy(deep=True), list(sensors))
        _RAW_TELEMETRY_CACHE.move_to_end(key)
        while len(_RAW_TELEMETRY_CACHE) > _RAW_CACHE_MAX_ENTRIES:
            _RAW_TELEMETRY_CACHE.popitem(last=False)


@dataclass
class PipelineArtifacts:
    dataset_name: str
    sensor_columns: List[str]
    dropped_constant_columns: List[str]
    num_train_timesteps: int
    num_val_timesteps: int
    num_test_timesteps: int
    num_train_windows: int
    num_val_windows: int
    num_test_windows: int
    test_anomaly_ratio: float
    window_size: int
    stride_train: int
    stride_test: int
    label_policy: str
    scaler_path: str


class TelemetryPipeline:
    """
    End-to-end data pipeline managing preprocessing, zero-leakage splits,
    and PyTorch DataLoader generation.
    """

    def __init__(
        self,
        dataset_name: str,
        data_dir: Union[str, Path],
        window_size: int = 128,
        stride_train: int = 32,
        stride_test: int = 32,
        val_ratio: float = 0.2,
        scale_method: str = "standard",
        drop_constants: bool = True,
        label_policy: str = "any",
        batch_size: int = 64,
        output_dir: Union[str, Path] = "data/processed",
        cache_raw: bool = True,
    ):
        self.dataset_name = dataset_name.upper()
        self.data_dir = Path(data_dir)
        self.window_size = window_size
        self.stride_train = stride_train
        self.stride_test = stride_test
        self.val_ratio = val_ratio
        self.scale_method = scale_method
        self.drop_constants = drop_constants
        self.label_policy = LabelPolicy(label_policy)
        self.batch_size = batch_size
        self.output_dir = Path(output_dir) / dataset_name.lower()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_raw = cache_raw

        self.scaler = IndustrialScaler(method=scale_method)
        self.sensor_columns: List[str] = []
        self.dropped_constants: List[str] = []
        self.train_medians: Union[Dict[str, float], pd.Series] = {}
        self.initial_sensors: List[str] = []
        self.artifacts: Optional[PipelineArtifacts] = None

    def _raw_cache_key(self, split: str, max_rows: Optional[int]) -> Tuple[Any, ...]:
        dataset_tag = "WADI" if "WADI" in self.dataset_name else ("SWAT" if "SWAT" in self.dataset_name else self.dataset_name)
        return (
            str(self.data_dir.resolve()),
            dataset_tag,
            split,
            max_rows,
            _dataset_fs_signature(self.data_dir, self.dataset_name),
            id(load_raw_wadi),
            id(load_raw_swat),
        )

    def load_source_preprocessing_state(
        self,
        normalization_stats: Dict[str, Any],
        sensor_columns: Optional[List[str]] = None,
        train_medians: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Restores source-domain normalization statistics (without fitting on target data)
        for strict zero-shot inference.
        """
        scaler = IndustrialScaler.from_dict(normalization_stats)
        self.scaler = scaler
        self.scale_method = scaler.method
        self.sensor_columns = list(sensor_columns) if sensor_columns is not None else list(scaler.feature_names_)
        self.dropped_constants = []
        if train_medians:
            self.train_medians = pd.Series(train_medians)
        else:
            self.train_medians = pd.Series({c: 0.0 for c in self.sensor_columns})

    def load_raw_data(
        self,
        normal_max_rows: Optional[int] = None,
        attack_max_rows: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
        """
        Loads raw telemetry DataFrames and initial sensor column names without modifying them.
        """
        print(f"[{self.dataset_name}] Loading raw telemetry from {self.data_dir}...")
        if "WADI" in self.dataset_name:
            df_norm_raw, df_att_raw, initial_sensors = load_raw_wadi(
                self.data_dir,
                normal_max_rows=normal_max_rows,
                attack_max_rows=attack_max_rows,
            )
        elif "SWAT" in self.dataset_name:
            df_norm_raw, df_att_raw, initial_sensors = load_raw_swat(
                self.data_dir,
                rows_per_file=normal_max_rows,
            )
        else:
            raise ValueError(f"Unknown dataset '{self.dataset_name}', expected 'WADI' or 'SWAT'")
        self.initial_sensors = list(initial_sensors)
        return df_norm_raw, df_att_raw, initial_sensors

    def load_normal_data(self, normal_max_rows: Optional[int] = None) -> Tuple[pd.DataFrame, List[str]]:
        """Loads ONLY normal telemetry without touching attack data (with safe raw caching)."""
        if getattr(self.load_raw_data, "__func__", None) is not TelemetryPipeline.load_raw_data:
            df_norm_raw, _, initial_sensors = self.load_raw_data(normal_max_rows=normal_max_rows)
            self.initial_sensors = list(initial_sensors)
            return df_norm_raw, initial_sensors

        if self.cache_raw:
            cached = _cache_get(self._raw_cache_key("normal", normal_max_rows))
            if cached is None and normal_max_rows is not None:
                full_cached = _cache_get(self._raw_cache_key("normal", None))
                if full_cached is not None:
                    df_full, full_sensors = full_cached
                    cached = (df_full.iloc[:normal_max_rows].copy(deep=True), full_sensors)
            if cached is not None:
                df_norm_raw, initial_sensors = cached
                self.initial_sensors = list(initial_sensors)
                return df_norm_raw, initial_sensors

        if "WADI" in self.dataset_name:
            df_norm_raw, _, initial_sensors = load_raw_wadi(self.data_dir, normal_max_rows=normal_max_rows, attack_max_rows=1)
            if self.cache_raw:
                _cache_put(self._raw_cache_key("normal", normal_max_rows), df_norm_raw, initial_sensors)
        elif "SWAT" in self.dataset_name:
            df_norm_raw, df_att_raw, initial_sensors = load_raw_swat(self.data_dir, rows_per_file=normal_max_rows)
            if self.cache_raw:
                _cache_put(self._raw_cache_key("normal", normal_max_rows), df_norm_raw, initial_sensors)
                if normal_max_rows is None:
                    _cache_put(self._raw_cache_key("attack", None), df_att_raw, initial_sensors)
        else:
            raise ValueError(f"Unknown dataset '{self.dataset_name}'")
        self.initial_sensors = list(initial_sensors)
        return df_norm_raw.copy(deep=True), list(initial_sensors)

    def load_attack_data(self, attack_max_rows: Optional[int] = None) -> Tuple[pd.DataFrame, List[str]]:
        """Loads attack/test telemetry lazily for quarantined evaluation (with safe raw caching)."""
        if getattr(self.load_raw_data, "__func__", None) is not TelemetryPipeline.load_raw_data:
            _, df_att_raw, initial_sensors = self.load_raw_data(attack_max_rows=attack_max_rows)
            return df_att_raw, list(initial_sensors)

        if self.cache_raw:
            cached = _cache_get(self._raw_cache_key("attack", attack_max_rows))
            if cached is None and attack_max_rows is not None:
                full_cached = _cache_get(self._raw_cache_key("attack", None))
                if full_cached is not None:
                    df_full, full_sensors = full_cached
                    cached = (df_full.iloc[:attack_max_rows].copy(deep=True), full_sensors)
            if cached is not None:
                return cached

        if "WADI" in self.dataset_name:
            _, df_att_raw, initial_sensors = load_raw_wadi(self.data_dir, normal_max_rows=1, attack_max_rows=attack_max_rows)
            if self.cache_raw:
                _cache_put(self._raw_cache_key("attack", attack_max_rows), df_att_raw, initial_sensors)
        elif "SWAT" in self.dataset_name:
            df_norm_raw, df_att_raw, initial_sensors = load_raw_swat(self.data_dir)
            if self.cache_raw:
                _cache_put(self._raw_cache_key("normal", None), df_norm_raw, initial_sensors)
                _cache_put(self._raw_cache_key("attack", None), df_att_raw, initial_sensors)
            if attack_max_rows is not None:
                df_att_raw = df_att_raw.iloc[:attack_max_rows].copy(deep=True)
        else:
            raise ValueError(f"Unknown dataset '{self.dataset_name}'")
        return df_att_raw.copy(deep=True), list(initial_sensors)

    def run(
        self,
        normal_max_rows: Optional[int] = None,
        attack_max_rows: Optional[int] = None,
    ) -> Tuple[SlidingWindowDataset, SlidingWindowDataset, SlidingWindowDataset]:
        """
        Executes the entire zero-leakage pipeline on full training data.

        Returns:
            train_dataset: Normal training sliding windows.
            val_dataset: Normal validation sliding windows.
            test_dataset: Attack/test sliding windows with labels.
        """
        df_norm_raw, df_att_raw, initial_sensors = self.load_raw_data(
            normal_max_rows=normal_max_rows,
            attack_max_rows=attack_max_rows,
        )

        # 2. Chronological Split (Train vs Val)
        print(f"[{self.dataset_name}] 2. Chronological splitting (val_ratio={self.val_ratio})...")
        df_train_raw, df_val_raw = split_chronological_normal(
            df_norm_raw, val_ratio=self.val_ratio
        )

        # 3. Handle Missing Values (Train-Only Medians)
        print(f"[{self.dataset_name}] 3. Imputing missing values using train medians...")
        df_train, train_medians = handle_missing_values(df_train_raw, initial_sensors)
        df_val, _ = handle_missing_values(df_val_raw, initial_sensors, train_medians=train_medians)
        df_test, _ = handle_missing_values(df_att_raw, initial_sensors, train_medians=train_medians)

        # 4. Detect & Filter Constant Columns on Train
        active_sensors = list(initial_sensors)
        if self.drop_constants:
            print(f"[{self.dataset_name}] 4. Checking constant sensor columns on train split...")
            constant_cols = detect_constant_columns(df_train, active_sensors)
            self.dropped_constants = constant_cols
            if constant_cols:
                print(f"    Dropping {len(constant_cols)} constant features: {constant_cols[:5]}...")
                active_sensors = [c for c in active_sensors if c not in constant_cols]
        self.sensor_columns = active_sensors

        # 5. Fit Scaler ONLY on Training Split
        print(f"[{self.dataset_name}] 5. Fitting {self.scale_method} scaler strictly on train normal data...")
        self.scaler.fit(df_train, self.sensor_columns)
        scaler_file = self.output_dir / "scaler.json"
        self.scaler.save(scaler_file)

        # Transform splits
        X_train = self.scaler.transform(df_train)
        X_val = self.scaler.transform(df_val)
        X_test = self.scaler.transform(df_test)

        y_train = np.zeros(len(X_train), dtype=np.int64)
        y_val = np.zeros(len(X_val), dtype=np.int64)
        y_test = df_test["label"].to_numpy(dtype=np.int64)

        # 6. Build Window Datasets
        print(f"[{self.dataset_name}] 6. Creating sliding window datasets (L={self.window_size}, S_train={self.stride_train}, S_test={self.stride_test})...")
        train_dataset = SlidingWindowDataset(
            X_train, y_train, window_size=self.window_size, stride=self.stride_train, label_policy=self.label_policy
        )
        val_dataset = SlidingWindowDataset(
            X_val, y_val, window_size=self.window_size, stride=self.stride_train, label_policy=self.label_policy
        )
        test_dataset = SlidingWindowDataset(
            X_test, y_test, window_size=self.window_size, stride=self.stride_test, label_policy=self.label_policy
        )

        # Calculate test anomaly ratio
        test_labels = [test_dataset[i][1].item() if test_dataset[i][1].ndim == 0 else test_dataset[i][1].any().item() for i in range(len(test_dataset))]
        anomaly_ratio = float(np.mean(test_labels)) if test_labels else 0.0

        # Save metadata and contract
        self.artifacts = PipelineArtifacts(
            dataset_name=self.dataset_name,
            sensor_columns=self.sensor_columns,
            dropped_constant_columns=self.dropped_constants,
            num_train_timesteps=len(X_train),
            num_val_timesteps=len(X_val),
            num_test_timesteps=len(X_test),
            num_train_windows=len(train_dataset),
            num_val_windows=len(val_dataset),
            num_test_windows=len(test_dataset),
            test_anomaly_ratio=round(anomaly_ratio, 4),
            window_size=self.window_size,
            stride_train=self.stride_train,
            stride_test=self.stride_test,
            label_policy=self.label_policy.value,
            scaler_path=str(scaler_file),
        )

        metadata_file = self.output_dir / "pipeline_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(asdict(self.artifacts), f, indent=2)

        print(f"[{self.dataset_name}] [OK] Pipeline complete. Windows: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
        print(f"    Features: {len(self.sensor_columns)} active sensors (dropped {len(self.dropped_constants)} constants)")
        print(f"    Test window anomaly ratio: {self.artifacts.test_anomaly_ratio * 100:.2f}%")
        print(f"    Artifacts saved to {self.output_dir}")

        return train_dataset, val_dataset, test_dataset

    def run_target_budget(
        self,
        budget_percent: float,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        embargo_steps: Optional[int] = None,
        normal_max_rows: Optional[int] = None,
        prepare_test: bool = False,
        attack_max_rows: Optional[int] = None,
    ) -> Tuple[
        Optional[SlidingWindowDataset],
        Optional[SlidingWindowDataset],
        Optional[SlidingWindowDataset],
        Optional[SlidingWindowDataset],
        Dict[str, Any],
    ]:
        """
        Executes canonical raw-timeline budget partitioning BEFORE preprocessing.

        Guarantees:
        1. Strict budget ceiling: T_budget = floor(T_avail * (budget_percent / 100.0)). No silent expansion.
        2. Constant column detection runs EXCLUSIVELY on the allocated raw training partition.
        3. Missing-value imputation statistics (medians) are computed EXCLUSIVELY on raw train partition.
        4. IndustrialScaler is fitted EXCLUSIVELY on the raw train partition (zero target leakage).
        5. Embargo gaps >= window_size strictly separate train, validation, and calibration raw ranges.
        6. Calibration split NEVER reuses training data.
        7. Procedural quarantine: test telemetry is NOT transformed during budget partitioning
           (unless prepare_test=True is explicitly requested).
        """
        # Reset per-budget fitted preprocessing artifacts before loading/partitioning
        # so reusing a TelemetryPipeline instance never leaks scaler or constant-feature state.
        self.scaler = IndustrialScaler(method=self.scale_method)
        self.sensor_columns = []
        self.dropped_constants = []
        self.train_medians = {}

        df_norm_raw, initial_sensors = self.load_normal_data(normal_max_rows=normal_max_rows)
        T_avail = len(df_norm_raw)

        if budget_percent == 0.0:
            manifest = {
                "budget_percent": 0.0,
                "protocol": "strict_zero_shot",
                "total_available_raw_rows": T_avail,
                "total_budgeted_raw_rows": 0,
                "exact_raw_fraction": 0.0,
                "train_raw_range": [],
                "val_raw_range": [],
                "cal_raw_range": [],
                "embargo_steps": embargo_steps or self.window_size,
                "scaler_fit_range": [],
                "imputation_fit_range": [],
                "constant_columns_fit_range": [],
                "active_sensor_columns": list(initial_sensors),
                "dropped_constant_columns": [],
                "num_active_features": len(initial_sensors),
                "test_labels_accessed_during_training": False,
                "test_labels_accessed_during_calibration": False,
                "test_telemetry_quarantined": True,
                "num_train_windows": 0,
                "num_val_windows": 0,
                "num_cal_windows": 0,
                "num_test_windows": 0,
            }
            return None, None, None, None, manifest

        # Use canonical partitioner to guarantee unified policy across codebase
        T_budget, train_range, val_range, cal_range, embargo = partition_raw_timeline_budget(
            total_available_rows=T_avail,
            budget_percent=budget_percent,
            window_size=self.window_size,
            embargo_steps=embargo_steps,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

        # 1. Slice raw partitions from normal telemetry
        df_train_raw = df_norm_raw.iloc[train_range[0] : train_range[1]].copy()
        df_val_raw = df_norm_raw.iloc[val_range[0] : val_range[1]].copy() if val_range else None
        df_cal_raw = df_norm_raw.iloc[cal_range[0] : cal_range[1]].copy() if cal_range else None

        # 2. Detect constant features STRICTLY on train partition
        active_sensors = list(initial_sensors)
        if self.drop_constants:
            constant_cols = detect_constant_columns(df_train_raw, active_sensors)
            self.dropped_constants = constant_cols
            if constant_cols:
                active_sensors = [c for c in active_sensors if c not in constant_cols]
        else:
            self.dropped_constants = []
        self.sensor_columns = active_sensors

        # 3. Missing-value imputation medians computed STRICTLY on train partition
        df_train_imp, train_medians = handle_missing_values(df_train_raw, active_sensors)
        self.train_medians = train_medians
        df_val_imp, _ = (
            handle_missing_values(df_val_raw, active_sensors, train_medians=train_medians)
            if df_val_raw is not None
            else (None, None)
        )
        df_cal_imp, _ = (
            handle_missing_values(df_cal_raw, active_sensors, train_medians=train_medians)
            if df_cal_raw is not None
            else (None, None)
        )

        # 4. Scaler fitted STRICTLY on train partition
        self.scaler = IndustrialScaler(method=self.scale_method)
        self.scaler.fit(df_train_imp, active_sensors)

        X_train = self.scaler.transform(df_train_imp)
        X_val = self.scaler.transform(df_val_imp) if df_val_imp is not None else None
        X_cal = self.scaler.transform(df_cal_imp) if df_cal_imp is not None else None

        y_train = np.zeros(len(X_train), dtype=np.int64)
        y_val = np.zeros(len(X_val), dtype=np.int64) if X_val is not None else None
        y_cal = np.zeros(len(X_cal), dtype=np.int64) if X_cal is not None else None

        # 5. Build sliding window datasets
        train_ds = (
            SlidingWindowDataset(X_train, y_train, window_size=self.window_size, stride=self.stride_train, label_policy=self.label_policy)
            if len(X_train) >= self.window_size
            else None
        )
        val_ds = (
            SlidingWindowDataset(X_val, y_val, window_size=self.window_size, stride=self.stride_train, label_policy=self.label_policy)
            if X_val is not None and len(X_val) >= self.window_size
            else None
        )
        cal_ds = (
            SlidingWindowDataset(X_cal, y_cal, window_size=self.window_size, stride=self.stride_train, label_policy=self.label_policy)
            if X_cal is not None and len(X_cal) >= self.window_size
            else None
        )

        # Procedural quarantine: prepare test dataset only if requested
        if prepare_test:
            test_ds = self.prepare_test_dataset(attack_max_rows=attack_max_rows)
            test_quarantined = False
            num_test_win = len(test_ds)
        else:
            test_ds = None
            test_quarantined = True
            num_test_win = 0

        manifest = {
            "budget_percent": budget_percent,
            "protocol": "strict_inclusive_raw_timeline",
            "total_available_raw_rows": T_avail,
            "total_budgeted_raw_rows": T_budget,
            "exact_raw_fraction": round(T_budget / T_avail, 5),
            "train_raw_range": list(train_range),
            "val_raw_range": list(val_range) if val_range else [],
            "cal_raw_range": list(cal_range) if cal_range else [],
            "embargo_steps": embargo,
            "scaler_fit_range": list(train_range),
            "imputation_fit_range": list(train_range),
            "constant_columns_fit_range": list(train_range),
            "dropped_constant_columns": self.dropped_constants,
            "active_sensor_columns": self.sensor_columns,
            "num_active_features": len(self.sensor_columns),
            "test_labels_accessed_during_training": False,
            "test_labels_accessed_during_calibration": False,
            "test_telemetry_quarantined": test_quarantined,
            "num_train_windows": len(train_ds) if train_ds else 0,
            "num_val_windows": len(val_ds) if val_ds else 0,
            "num_cal_windows": len(cal_ds) if cal_ds else 0,
            "num_test_windows": num_test_win,
        }

        return train_ds, val_ds, cal_ds, test_ds, manifest

    def prepare_test_dataset(
        self,
        attack_max_rows: Optional[int] = None,
    ) -> SlidingWindowDataset:
        """
        Prepares test sliding window dataset lazily using the frozen training scaler and active sensors.
        Enforces strict procedural quarantine: called only after training and calibration are finalized.
        """
        if getattr(self.scaler, "mean_", None) is None and getattr(self.scaler, "min_", None) is None:
            raise RuntimeError("Cannot prepare test dataset: IndustrialScaler has not been fitted on training split.")

        df_att_raw, initial_sensors = self.load_attack_data(attack_max_rows=attack_max_rows)
        active_sensors = self.sensor_columns if self.sensor_columns else list(initial_sensors)

        df_test_imp, _ = handle_missing_values(df_att_raw, active_sensors, train_medians=self.train_medians)
        X_test = self.scaler.transform(df_test_imp)
        y_test = df_att_raw["label"].to_numpy(dtype=np.int64)

        test_ds = SlidingWindowDataset(
            X_test, y_test, window_size=self.window_size, stride=self.stride_test, label_policy=self.label_policy
        )
        return test_ds

    def get_dataloaders(
        self,
        train_dataset: SlidingWindowDataset,
        val_dataset: SlidingWindowDataset,
        test_dataset: SlidingWindowDataset,
        num_workers: int = 0,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Creates PyTorch DataLoaders.
        """
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,  # Shuffle windows during training
            num_workers=num_workers,
            pin_memory=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )
        return train_loader, val_loader, test_loader


__all__ = [
    "PipelineArtifacts",
    "TelemetryPipeline",
    "clear_raw_telemetry_cache",
]
