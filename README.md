# ORBIT: Operational Resilience Benchmark for Industrial Time-Series

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests: 72 Passing](https://img.shields.io/badge/tests-72%20passing-2ea44f.svg)](#2-testing)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Self-Supervised Temporal Pretraining and Parameter-Efficient Few-Shot Adaptation for Multivariate Industrial Anomaly Detection**

**Authors:** Ayan Biswas (CSM25032), Mihir Kumar (CSM25008)

---

## Abstract

Industrial Cyber-Physical Systems (CPS)—such as municipal water treatment and water distribution facilities—produce high-dimensional multivariate SCADA/PLC telemetry governed by physical conservation laws and closed-loop feedback. Unsupervised anomaly detection in newly commissioned plants faces two persistent barriers: (1) labeled attack telemetry is unsafe and impractical to collect in live infrastructure, and (2) heterogeneous sensor-actuator schemas prevent direct cross-facility deployment.

**ORBIT** investigates whether self-supervised masked temporal pretraining on historical physical telemetry from a source plant (**WADI A2**, 92 active channels) captures transferable process dynamics that improve anomaly detection when adapted to an unseen target plant (**SWaT A8**, up to 52 active channels) under strictly budgeted target normal telemetry (`0%`, `1%`, `5%`, `10%`, `100%`). To ensure scientific validity, ORBIT enforces **raw-timeline budget partitioning** prior to any preprocessing, **train-only constant filtering, imputation, and scaling**, **physical embargo gaps** ($\ge L$) between partitions, **continuous timestamp score reconstruction**, and **globally optimal 1-to-1 Kuhn-Munkres bipartite event matching**.

---

## Key Contributions

1. **Decoupled Cross-Schema Architecture:** Separates facility-specific input/output sensor projections (`DomainInputProjection`, `DomainReconstructionHead`, and physical `ModalityGroupedInputProjection`) from a shared Pre-LN Temporal Transformer backbone (`d_model=64`, `nhead=4`, `num_layers=3`) adapted via zero-initialized `TemporalAdapterLayer` bottlenecks (`d_adapter=16`, ~`8.35%` trainable parameters).
2. **Leakage-Free Raw-Timeline Budgeting (`STRICT_INCLUSIVE`):** Slices un-normalized raw target telemetry before preprocessing, fits `IndustrialScaler` and constant-feature masks exclusively on the training partition, isolates test telemetry via lazy loading, and inserts physical embargo gaps ($\ge 128$ steps) between train, validation, and calibration slices.
3. **Strict Zero-Shot & Calibration Integrity:** Rejects uncalibrated random projections across mismatched or differently ordered sensor schemas (`CheckpointValidationError`) and calibrates anomaly thresholds on timestamp-reconstructed calibration scores matching test-time aggregation semantics.
4. **Honest Timestamp & Optimal Bipartite Event Evaluation:** Reports unadjusted timestamp AUROC, PR-AUC, and F1 alongside Point-Adjusted metrics and maximum-cardinality maximum-weight Kuhn-Munkres (`scipy.optimize.linear_sum_assignment`) event matching.
5. **Bidirectional & Multi-Seed Benchmarking:** Evaluates `WADI → SWaT` across 5 seeds (`[42, 123, 456, 789, 1011]`) with 95% bootstrap confidence intervals and paired Wilcoxon signed-rank tests, plus reverse `SWaT → WADI` transfer.

---

## Architecture & Methodology

```text
Target Telemetry X [B, L=128, F_tgt]
        │
        ▼
DomainInputProjection (F_tgt → 64 + LayerNorm)          [Trainable]
  (or ModalityGroupedInputProjection: Flow/Level/Pressure/Analytical/Actuator)
        │
        ▼
Sinusoidal PositionalEncoding [B, 128, 64]              [Fixed]
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  3× Pre-LN Transformer Encoder Blocks (nhead=4, d_ff=256)       │ [Frozen: 91.65%]
│   └─ Interleaved TemporalAdapterLayer:                          │
│      h + s · W_up(GELU(W_down(LayerNorm(h))))   (64 → 16 → 64)  │ [Trainable: 8.35%]
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
DomainReconstructionHead (64 → F_tgt)                   [Trainable]
        │
        ▼
Reconstructed Telemetry X_hat [B, L=128, F_tgt]
```

### Self-Supervised Pretraining (`ORBITPretrainer`)
- **Hybrid Temporal Block Masking (`mask_ratio=0.20`):** Masks contiguous spans of `4–16` timesteps across random subsets of `50–100%` of sensors plus `5%` random token masking, preventing trivial interpolation.
- **Objective:** Computes MSE strictly over masked coordinates: $\mathcal{L}_{\text{pretrain}} = \frac{\sum M \odot (X - \hat{X})^2}{\sum M + \epsilon}$.

---

## Experimental Setup

| Role | Dataset | Raw Source | Active Channels | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Source (Pretraining)** | **WADI A2** (Nov 2019) | `WADI_14days_new.csv`, `WADI_attackdataLABLE.csv` | `92` | 4 all-null + 31 constant cols dropped; 19,611 train / 4,900 val / 5,397 test windows |
| **Target (Few-Shot)** | **SWaT A8** (June–July 2021) | 36 daily SCADA CSVs | up to `52` | 85,001 normal rows; 31,992 attack-test rows (14 GT events; `5.82%` window anomaly ratio) |

- **Control Baselines:** `LSTMAutoencoder` (2-layer encoder/decoder), `TransformerAutoencoder` (trained from scratch on budgeted target data), `AdaptedTransformerModel` (`ADAPTER` mode), and `AdaptedTransformerModel` (`FULL_FINETUNE` mode).
- **Windowing & Thresholding:** $L = 128$, $S = 32$, mean timestamp score reconstruction across overlapping windows, 99th-percentile calibration threshold (`val_loader` / `cal_loader`), terminal-epoch checkpointing when no validation split exists (`no_val_policy="terminal"`).

---

## Results

### 1. Pretraining Convergence (`WADI` & `SWaT`)
- **WADI A2 (`92` features, 6 epochs):** Masked validation MSE decreased from `0.3735` (epoch 1) to **`0.1894`** (epoch 6); exported source 99th-percentile validation threshold = `1.3766`.
- **SWaT A8 (`52` features, 6 epochs):** Masked validation MSE decreased from `0.4205` (epoch 1) to **`0.1940`** (epoch 6); exported source 99th-percentile validation threshold = `1.0596`.

<p align="center">
  <img src="ORBIT_RESEARCH_PROGRESS_REPORT/figures/fig2_pretraining_loss.png" alt="WADI Pretraining Loss Curve" width="62%">
</p>

### 2. `WADI → SWaT` Multi-Seed Transfer Benchmark (`n = 5` seeds)

All results below are from the post-repair raw-timeline benchmark (`results/transfer_experiments/wadi_to_swat_repaired/`) across seeds `[42, 123, 456, 789, 1011]`:

| Budget | Model | Timestamp AUROC | Timestamp PR-AUC | Timestamp F1 | Event F1 (Optimal) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0.0%** | Strict Zero-Shot | `UNAVAILABLE` *(mismatched schema `92 → 52` without sensor map)* | — | — | — |
| **1.0%** | LSTM Autoencoder | `0.5764 ± 0.0113` | `0.0195 ± 0.0005` | `0.0344 ± 0.0000` | `0.1333 ± 0.0000` |
| **1.0%** | Scratch Transformer | `0.5159 ± 0.0425` | `0.0177 ± 0.0016` | `0.0344 ± 0.0000` | `0.1333 ± 0.0000` |
| **1.0%** | **ORBIT Pretrained + Adapter** | `0.5712 ± 0.0697` | **`0.0209 ± 0.0042`** | `0.0344 ± 0.0000` | `0.1333 ± 0.0000` |
| **1.0%** | Pretrained + Full Fine-Tune | `0.5432 ± 0.0754` | `0.0191 ± 0.0020` | `0.0344 ± 0.0000` | `0.1333 ± 0.0000` |
| **5.0%** | LSTM Autoencoder | `0.5101 ± 0.0045` | `0.0173 ± 0.0003` | `0.0274 ± 0.0034` | **`0.1810 ± 0.0197`** |
| **5.0%** | Scratch Transformer | `0.4781 ± 0.0099` | `0.0158 ± 0.0002` | **`0.0422 ± 0.0006`** | `0.1110 ± 0.0380` |
| **5.0%** | **ORBIT Pretrained + Adapter** | **`0.5162 ± 0.0398`** | **`0.0183 ± 0.0026`** | `0.0371 ± 0.0087` | `0.1630 ± 0.0082` |
| **5.0%** | Pretrained + Full Fine-Tune | `0.4637 ± 0.0270` | `0.0155 ± 0.0008` | `0.0355 ± 0.0069` | `0.1579 ± 0.0225` |
| **10.0%** | LSTM Autoencoder | `0.7806 ± 0.0139` | `0.0972 ± 0.0192` | **`0.0479 ± 0.0001`** | **`0.0449 ± 0.0013`** |
| **10.0%** | Scratch Transformer | `0.8297 ± 0.0117` | `0.2375 ± 0.0612` | `0.0459 ± 0.0008` | `0.0309 ± 0.0049` |
| **10.0%** | **ORBIT Pretrained + Adapter** | **`0.8333 ± 0.0114`** | **`0.2533 ± 0.0789`** | `0.0472 ± 0.0014` | `0.0374 ± 0.0103` |
| **10.0%** | Pretrained + Full Fine-Tune | `0.8267 ± 0.0087` | `0.2375 ± 0.0707` | `0.0465 ± 0.0020` | `0.0341 ± 0.0072` |
| **100.0%** | LSTM Autoencoder | **`0.6481 ± 0.0790`** | **`0.0272 ± 0.0110`** | **`0.0555 ± 0.0366`** | `0.0783 ± 0.0139` |
| **100.0%** | Scratch Transformer | `0.5694 ± 0.0098` | `0.0198 ± 0.0005` | `0.0224 ± 0.0176` | `0.0526 ± 0.0313` |
| **100.0%** | **ORBIT Pretrained + Adapter** | `0.5862 ± 0.0298` | `0.0212 ± 0.0021` | `0.0454 ± 0.0028` | `0.0876 ± 0.0244` |
| **100.0%** | Pretrained + Full Fine-Tune | `0.5767 ± 0.0350` | `0.0204 ± 0.0017` | `0.0401 ± 0.0041` | **`0.0986 ± 0.0303`** |

<p align="center">
  <img src="ORBIT_RESEARCH_PROGRESS_REPORT/figures/fig1_budget_scaling_auroc_prauc.png" alt="WADI to SWaT AUROC and PR-AUC Scaling" width="95%">
</p>

<p align="center">
  <img src="ORBIT_RESEARCH_PROGRESS_REPORT/figures/fig3_event_vs_timestamp_f1.png" alt="Thresholded Timestamp F1 and Optimal Event F1" width="95%">
</p>

#### Key Empirical Observations & Honest Limitations
- **10% Few-Shot Regime:** `ORBIT Pretrained + Adapter` achieves the highest discrimination (`0.8333 ± 0.0114` AUROC, `0.2533 ± 0.0789` PR-AUC), significantly outperforming the `LSTM Autoencoder` (`+0.0526` AUROC, one-sided paired Wilcoxon $p = 0.0312$) using only `8.27%` trainable parameters. While `Adapter` shows positive mean AUROC deltas over `Scratch Transformer` across all 4 budgets (`+0.0553`, `+0.0381`, `+0.0036`, `+0.0168`) and over `Full Fine-Tune` (`+0.0279`, `+0.0525`, `+0.0066`, `+0.0095`), paired Wilcoxon tests against Transformer controls at $n=5$ do not cross $p < 0.05$ ($p \in [0.0625, 0.5000]$).
- **Root Cause of `1%`/`5%` Explosion & `100%` Collapse:** Channel-level diagnostics on `seed 42` show that (1) short `1%/5%` training prefixes retain quasi-constant tags (`FIT602`, `DPIT301`) whose z-scores clip at `±10` on later cycles, and (2) under SWaT A8's cross-week temporal split (June normal days vs. July attack days), multi-week drift on a few sensors (e.g., `AIT502`, `P101`, `MV201`) dominates unweighted channel-mean MSE across all July windows (`100%` AUROC `0.5862` with `mean` vs. `0.7259` with `median` for Adapter). Window-level RevIN-style mean centering was tested and rejected because subtracting window means erases sustained level/state attacks (`10%` AUROC dropped `0.8345 → 0.6343`).

### 3. Ablations: Feature-Median Aggregation & Modality-Grouped Adapters (`n = 5` seeds)

To test drift sensitivity without target-test leakage, we evaluated (a) channel-`median` error aggregation (`--feature-aggregation median`, `results/transfer_experiments/wadi_to_swat_median/`) and (b) physics-informed `ModalityGrouped` projections (`--use-modality-grouping`, `results/transfer_experiments/wadi_to_swat_modality_adapter/`) across all 5 seeds:

| Ablation Variant | 1.0% AUROC | 5.0% AUROC | 10.0% AUROC | 100.0% AUROC | Key Trade-Off / Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Adapter (`mean` agg, standard)** | `0.5712 ± 0.0697` | `0.5162 ± 0.0398` | **`0.8333 ± 0.0114`** | `0.5862 ± 0.0298` | Peak `10%` discrimination; vulnerable to `100%` channel drift |
| **Adapter (`median` agg, standard)** | `0.4332 ± 0.0950` | `0.4840 ± 0.0718` | `0.7540 ± 0.0596` | **`0.7259 ± 0.0590`** | Recovers `100%` AUROC (`+0.1397`); beats LSTM at `1%`, `5%`, `10%` ($p=0.0312$) |
| **Full FT / Scratch (`median` agg)** | `0.4303` / `0.4851` | `0.5308` / `0.5321` | `0.6626` / `0.7073` | `0.7773` / `0.7246` | Confirms `median` scoring resolves `100%` drift collapse across all architectures |
| **Modality-Grouped Adapter (`mean` agg)** | `0.5064 ± 0.0322` | `0.4913 ± 0.0195` | `0.8144 ± 0.0103` | `0.5796 ± 0.0134` | Highest `10%` Timestamp F1 (`0.0480`); slightly lower AUROC than dense projection |

### 4. Bidirectional Reverse Transfer (`SWaT → WADI`, `n = 3` seeds)

Evaluated across seeds `[42, 123, 456]` (`4` epochs, `results/transfer_experiments/swat_to_wadi/`) after SWaT masked pretraining (`0.1940` val MSE):

| Budget | Model | Timestamp AUROC | Timestamp PR-AUC | Timestamp F1 | Event F1 (Optimal) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0.0%** | Strict Zero-Shot | `UNAVAILABLE` *(52 → 123 unmapped channels)* | — | — | — |
| **1.0%** | LSTM / Scratch / Adapter / Full FT | **`0.6330`** / `0.6178` / `0.6152` / `0.6182` | **`0.1032`** / `0.0864` / `0.0899` / `0.0904` | **`0.1512`** / `0.1500` / `0.1454` / `0.1490` | **`0.0640`** / `0.0578` / `0.0521` / `0.0427` |
| **5.0%** | LSTM / Scratch / Adapter / Full FT | **`0.7125`** / `0.6920` / `0.6948` / `0.6902` | `0.1359` / `0.1361` / **`0.1400`** / `0.1388` | **`0.1579`** / `0.1239` / `0.1356` / `0.1214` | `0.0194` / `0.0186` / `0.0137` / **`0.0205`** |
| **10.0%** | LSTM / Scratch / Adapter / Full FT | `0.6810` / **`0.6968`** / `0.6937` / **`0.6968`** | `0.1226` / **`0.1399`** / `0.1389` / `0.1368` | `0.2049` / `0.2154` / **`0.2272`** / `0.2126` | `0.0170` / `0.0168` / `0.0159` / **`0.0179`** |

<p align="center">
  <img src="ORBIT_RESEARCH_PROGRESS_REPORT/figures/fig4_ablations_and_reverse.png" alt="Ablations and Bidirectional SWaT to WADI Transfer" width="95%">
</p>

### 5. Post-Repair In-Domain Baselines
- **SWaT A8 (`10` epochs, 80/20 split):**
  - `LSTMAutoencoder`: Timestamp AUROC `0.5950`, PR-AUC `0.0199`, Timestamp F1 `0.0542`, Event F1 `0.0759` (`3/14` events).
  - `TransformerAutoencoder`: Timestamp AUROC `0.5455`, PR-AUC `0.0199`, Timestamp F1 `0.0363`, Event F1 `0.1509` (`4/14` events).
- **WADI A2 (`6` epochs, 80/20 split):**
  - `LSTMAutoencoder`: Timestamp AUROC `0.6196`, PR-AUC `0.0987`, Timestamp F1 `0.1115`, Event F1 `0.0791` (`7/14` events).
  - `TransformerAutoencoder`: Timestamp AUROC `0.6656`, PR-AUC `0.2130`, Timestamp F1 `0.2139`, Event F1 `0.0390` (`9/14` events).

---

## Repository Structure

```text
ORBIT/
├── configs/
│   ├── data_config.yaml                  # Windowing & dataset path defaults
│   ├── transfer_config.yaml              # WADI -> SWaT 5-seed benchmark config
│   └── reverse_transfer_config.yaml      # SWaT -> WADI reverse transfer config
├── src/orbit/
│   ├── config.py                         # Dataset resolver, YAML loader, checkpoint checks
│   ├── data/                             # Raw loaders, train-only scaler, raw budget split, windowing
│   ├── models/                           # Temporal Transformer, ORBITPretrainer, LSTM AE, checkpoints
│   ├── adaptation/                       # TemporalAdapterLayer, ModalityGroupedProjection, raw budgets
│   ├── training/                         # ModelTrainer (terminal no-val policy), MaskedPretrainer
│   └── evaluation/                       # Timestamp score reconstruction, Kuhn-Munkres event matching
├── experiments/
│   ├── run_masked_pretraining.py         # Source-domain SSL pretraining
│   ├── run_transfer_experiments.py       # Multi-seed few-shot adaptation benchmark
│   ├── run_lstm_baseline.py              # In-domain LSTM baseline
│   ├── run_transformer_baseline.py       # In-domain Transformer baseline
│   ├── run_statistical_analysis.py       # Bootstrap CIs & paired Wilcoxon tests
│   └── generate_figures.py               # Publication-ready Matplotlib figures
├── tests/                                # 12 pytest modules (72 unit & integration tests)
├── ORBIT_RESEARCH_PROGRESS_REPORT/       # Progress report, slide deck & generated figures
├── RESEARCH_PROTOCOL.md                  # Formal scientific protocol & definitions
├── pyproject.toml                        # PEP 621 package & pytest config
└── requirements.txt
```

---

## Installation & Reproducibility

### 1. Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```
*(Optional for statistical analysis and plotting: `pip install matplotlib statsmodels`.)*

### 2. Testing
```powershell
pytest -v
```
Runs all **72 unit and integration tests** across 12 modules without requiring raw datasets (dataset-specific path tests skip gracefully if raw CSVs are absent).

### 3. Running the Full Pipeline
Place raw **WADI A2** and **SWaT A8** datasets under `datasets/` (paths configured in [configs/data_config.yaml](configs/data_config.yaml)):

```powershell
# 1. Prepare and verify data splits (optional inspection)
python -m orbit.data.prepare --dataset wadi
python -m orbit.data.prepare --dataset swat

# 2. Self-supervised masked pretraining on WADI (source)
python experiments/run_masked_pretraining.py --source-dataset wadi --epochs 6 --mask-ratio 0.20

# 3. Multi-seed WADI -> SWaT few-shot adaptation benchmark (standard + ablations)
python experiments/run_transfer_experiments.py --config configs/transfer_config.yaml
python experiments/run_transfer_experiments.py --config configs/transfer_config.yaml --budgets 1.0 5.0 10.0 100.0 --feature-aggregation median --out-dir results/transfer_experiments/wadi_to_swat_median
python experiments/run_transfer_experiments.py --config configs/transfer_config.yaml --budgets 1.0 5.0 10.0 100.0 --use-modality-grouping --models pretrained_adapter --out-dir results/transfer_experiments/wadi_to_swat_modality_adapter

# 4. Reverse SWaT -> WADI transfer
python experiments/run_masked_pretraining.py --source-dataset swat --epochs 6 --mask-ratio 0.20
python experiments/run_transfer_experiments.py --config configs/reverse_transfer_config.yaml --seeds 42 123 456

# 5. Statistical significance tests & publication figures
python experiments/run_statistical_analysis.py
python experiments/generate_figures.py
```

---

## Scientific Scope & Protocol

All budget accounting rules, zero-shot guardrails, continuous timestamp reconstruction equations, and optimal bipartite event matching definitions are formally specified in [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md). Both WADI and SWaT are indoor cyber-physical water testbeds; cross-facility transfer findings within water-infrastructure telemetry should not be extrapolated as universal generalization across unrelated industrial sectors.

---

## Citation

```bibtex
@misc{biswas2026orbit,
  title  = {ORBIT: Self-Supervised Temporal Pretraining and Few-Shot Adaptation for Multivariate Industrial Time-Series Anomaly Detection},
  author = {Biswas, Ayan and Kumar, Mihir},
  year   = {2026},
  url    = {https://github.com/not-ayan/Orbit}
}
```

---

## License

Released under the [MIT License](LICENSE).
