# ORBIT: Self-Supervised Temporal Pretraining and Few-Shot Adaptation for Multivariate Industrial Time-Series Anomaly Detection

### Academic Research Progress Report

**Authors:**  
**Ayan Biswas** — CSM25032  
**Mihir Kumar** — CSM25008  

**Project Title:** Operational Resilience Benchmark for Industrial Time-Series (ORBIT)  
**Report Version:** 2.6-RELEASE (Academic Progress Report)  
**Date:** November 2026  
**Research Status:** Ongoing Academic Research Project  
**Target Transfer Scope:** WADI-to-SWaT Cross-Facility Physical Telemetry Transfer  
**Authoritative Workspace Root:** `F:\ORBIT_Dataset`  
**Execution Runtime:** Python 3.14.0b1 / PyTorch 2.15.0+cpu (Windows x64)  

---

## Abstract

Industrial Cyber-Physical Systems (CPS)—such as municipal water treatment plants and water distribution facilities—generate high-dimensional, continuous multivariate telemetry under closed-loop Supervisory Control and Data Acquisition (SCADA) control. Detecting physical tampering, cyber-physical attacks, and cascading component failures in such infrastructure is vital to ensuring operational safety and resilience. However, machine-learning-based anomaly detection models face two fundamental bottlenecks: (1) physical anomalies are rare, unrepresentative, and unsafe to stage in live production facilities, and (2) industrial plants exhibit distinct physical sensor-actuator instrumentation topologies, preventing direct cross-facility transfer of supervised or fixed-schema models.

The **ORBIT** (Operational Resilience Benchmark for Industrial Time-Series) project investigates whether self-supervised temporal representation learning pre-trained on a sensor-dense source facility (the Water Distribution testbed, WADI, yielding 92 active telemetry channels) can capture generalizable physical process dynamics that improve unsupervised anomaly detection in an unseen target facility (the Secure Water Treatment testbed, SWaT, yielding 52 active telemetry channels), particularly under restricted target-data budgets (0%, 1%, 5%, 10%, and 100% of normal operational telemetry).

This academic research progress report documents the scientific, mathematical, architectural, and verification status of the ORBIT project. Following an independent code audit, pipeline hardening, and automated test verification (72 passed tests across 12 modules), we establish:
1. The modular data pipeline, self-supervised masked temporal reconstruction engine, parameter-efficient residual bottleneck adapters, modality-grouped sensor projections, continuous timestamp score reconstruction, and bipartite event-matching evaluator are implemented and verified.
2. A critical historical data leakage defect—wherein target few-shot scaling statistics and constant-sensor masks were fitted across the entire 68,000-row target training split prior to budget allocation—has been identified, quarantined, and replaced with a **raw-timeline budget partitioner** enforcing physical temporal embargo gaps.
3. Unresolved challenges and historical engineering issues (designated Issues A through H) have been characterized and Engineering Issues A, C, G, and H have been resolved; empirical limitations around heterogeneous zero-shot schemas, 1% calibration sample variance, and cross-week July regime drift on SWaT A8 are documented.
4. Historical pre-audit results remain isolated in a quarantine archive; post-repair 5-seed forward transfer (`WADI -> SWaT`, mean & median feature aggregation, plus modality-grouped adapters), 3-seed reverse transfer (`SWaT -> WADI`), and post-repair in-domain baselines have been executed and statistically analyzed.

This document serves as an authoritative progress record detailing the methodology, verified implementation, open limitations, and roadmap of this ongoing research.

**Keywords:** Industrial anomaly detection, multivariate time series, self-supervised learning, masked reconstruction, temporal Transformer, few-shot adaptation, domain transfer, SCADA, cyber-physical systems.

---

## 1. Introduction

Industrial Cyber-Physical Systems (CPS) govern essential physical infrastructure, including municipal water purification plants, water distribution facilities, and continuous industrial process installations. These facilities operate under Supervisory Control and Data Acquisition (SCADA) architectures, where physical sensors (flow meters, level transmitters, differential pressure gauges, chemical analyzers) and actuators (pumps, motorized valves, chemical dosing units) interact continuously with Programmable Logic Controllers (PLCs) under closed-loop feedback control.

Safeguarding CPS installations against physical faults, sensor degradation, and coordinated cyber-physical attacks is critical. Malicious actuator manipulation or spoofing of physical sensor telemetry can lead to equipment damage, tank overflows, or unsafe water quality before human operators recognize the underlying fault. Consequently, automated multivariate time-series anomaly detection on physical historian telemetry has become a central operational requirement.

However, deploying machine learning anomaly detectors in industrial plants faces two structural barriers:
1. **Absence of Labeled Attack Telemetry:** Operational industrial facilities are built for steady-state reliability; physical failures are infrequent, and cyber-physical attacks cannot safely be staged on live municipal infrastructure to collect supervised training labels. Models must therefore rely on unsupervised or self-supervised learning from normal operating telemetry alone.
2. **Facility-Specific Sensor Topologies and Cold-Start Delays:** Traditional unsupervised detectors (e.g., Autoencoders, One-Class SVMs) require extensive historical normal telemetry (often weeks of steady-state operation) to establish reliable baselines. Newly commissioned facilities experience an extended "cold-start" window prior to deployment. Furthermore, because plants differ in physical instrumentation counts, channel identities, and process stages, trained models cannot be transferred across plants without accounting for schema differences.

The **ORBIT** research project addresses this cold-start cross-facility problem. Its central research question is:

> *"Can self-supervised temporal pretraining improve multivariate time-series anomaly detection when a model adapts to a previously unseen industrial system using only a small amount of target-domain normal telemetry?"*

To evaluate this question, ORBIT transfers representations learned via self-supervised masked temporal reconstruction on continuous physical historian telemetry from the **WADI** water distribution testbed to the **SWaT** water treatment testbed using lightweight residual bottleneck adapters under controlled target-data budgets (0%, 1%, 5%, 10%, and 100%).

---

## 2. Research Background and Motivation

### 2.1 Industrial SCADA Telemetry Characteristics
Industrial process automation is organized hierarchically across physical equipment (tanks, pipes, pumps, valves), PLC direct-control loops reading sensor voltages and driving actuators, and SCADA historians recording multivariate physical time series (typically at 1 Hz).

Multivariate physical telemetry exhibits characteristics distinct from general-purpose time series:
- **Mixed Continuous and Discrete Streams:** Telemetry combines continuous physical quantities (tank levels in millimeters, flow rates, pH, ORP, differential pressures) with discrete actuator states (pump on/off, motorized valve open/closed).
- **Physical Conservation Dynamics:** Normal operating trajectories obey underlying physical laws (conservation of mass across tanks, pump head-flow relations, hydraulic propagation lags). Opening an upstream valve produces predictable downstream flow and tank-level transients.
- **Closed-Loop PLC Feedback:** Automated logic induces cyclical steady-state operating regimes, hysteresis bounds, and deterministic backwash sequences.

### 2.2 Cyber-Physical Attack Vectors
Rather than IT traffic anomalies, cyber-physical attacks against physical industrial processes disrupt physical telemetry invariants:
- **Sensor Telemetry Spoofing:** Reported sensor readings sent to SCADA historians are altered or frozen—for example, holding a tank level indicator steady while an inlet pump remains energized—causing physical overflows without triggering simple threshold alarms.
- **Actuator Manipulation:** Unauthorized PLC commands alter dosing pumps or valve states out of phase with downstream flow and chemical analyzers.
- **Coordinated Multi-Stage Sabotage:** Simultaneous manipulation of interdependent sensors and actuators designed to mimic nominal steady-state readings on individual tags while violating cross-sensor correlations.

Because live attack data is unavailable during commissioning, anomaly detectors must characterize normal physical coordination purely from normal telemetry and score deviations via reconstruction error.

### 2.3 Self-Supervised Learning and Parameter-Efficient Transfer
Self-Supervised Learning (SSL) via masked reconstruction enables temporal encoders to learn cross-channel correlations and local inertia without supervised labels. Masking contiguous time spans forces a model to infer missing sensor behavior from neighboring timestamps and correlated sensors rather than memorizing trivial identity mappings.

In cross-facility industrial transfer, **sensor schema mismatch** prevents direct weight reuse: the WADI source schema yields 92 active features, whereas the SWaT target schema yields 52 active features. ORBIT resolves this mismatch by separating the model into:
1. Domain-specific linear/norm input projections and linear output reconstruction heads sized to each plant's active sensor count.
2. A shared, domain-agnostic **Temporal Transformer Encoder Backbone** operating in latent space ($d_{\text{model}} = 64$).
3. Low-rank **Residual Bottleneck Adapters** ($d_{\text{adapter}} = 16$) inserted per Transformer layer, enabling adaptation with $8.35\%$ trainable parameters while keeping the pretrained backbone frozen.

---

## 3. Research Objectives and Hypotheses

### 3.1 Primary Research Objectives
1. **Modular Cross-Schema Architecture:** Separate facility-specific sensor projections from shared temporal attention layers to permit weight transfer across heterogeneous instrumentation schemas ($92 \to 52$).
2. **Leakage-Free Raw-Timeline Budgeting:** Implement strict raw-timestamp budget partitioning prior to preprocessing, scaling, or windowing, enforced via physical embargo gaps.
3. **Controlled Baseline Comparisons:** Evaluate Parameter-Efficient Adapter adaptation against LSTM Autoencoders, Scratch Transformers, and Full Fine-Tuning across 0%, 1%, 5%, 10%, and 100% target budgets.
4. **Continuous Timestamp & Event-Level Scoring:** Project overlapping sliding-window reconstruction errors back onto continuous physical timestamps and measure detection using optimal one-to-one bipartite Kuhn-Munkres event matching alongside timestamp metrics.

### 3.2 Formal Scientific Hypotheses

#### Hypothesis 1 (Few-Shot Transfer Superiority)
- **Null Hypothesis ($H_{0, 1}$):** Across constrained target budgets $B \in \{1\%, 5\%, 10\%\}$, the event-level $F_1$ score of the Pretrained Transformer with Bottleneck Adapters ($\mathcal{M}_{\text{adapter}}$) is less than or equal to an identical Transformer trained from scratch ($\mathcal{M}_{\text{scratch}}$):
  $$\mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{adapter}}; B)] \le \mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{scratch}}; B)]$$
- **Alternative Hypothesis ($H_{1, 1}$):** Self-supervised temporal pretraining imparts inductive bias that improves detection over scratch training in scarce-data regimes:
  $$\mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{adapter}}; B)] > \mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{scratch}}; B)]$$

#### Hypothesis 2 (Adapter Regularization at Low Data Budgets)
- **Null Hypothesis ($H_{0, 2}$):** At $B = 1\%$ target data, updating all model parameters ($\mathcal{M}_{\text{full\_ft}}$) yields equal or higher event $F_1$ than adapter-only adaptation ($\mathcal{M}_{\text{adapter}}$):
  $$\mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{full\_ft}}; B=1\%)] \ge \mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{adapter}}; B=1\%)]$$
- **Alternative Hypothesis ($H_{1, 2}$):** Full fine-tuning on tiny budgets overfits limited windows and degrades generalization relative to frozen-backbone adapter adaptation:
  $$\mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{adapter}}; B=1\%)] > \mathbb{E}[F_{1, \text{event}}(\mathcal{M}_{\text{full\_ft}}; B=1\%)]$$

---

## 4. Dataset and Experimental Setting

### 4.1 Operational Testbeds and Roles
ORBIT evaluates cross-facility physical telemetry transfer using two public water-infrastructure historian datasets created by iTrust at the Singapore University of Technology and Design (SUTD). **All datasets evaluated by ORBIT consist strictly of physical PLC/SCADA historian sensor-actuator telemetry.**

```
+--------------------------------------------------------------------+
|            ORBIT CROSS-FACILITY PHYSICAL TELEMETRY SETTING         |
|                                                                    |
|  SOURCE DOMAIN: WaDi.A2 (2019)       TARGET DOMAIN: SWaT.A8 (2021) |
|  Water Distribution Testbed          Secure Water Treatment Plant  |
|  - Process: Reservoir & Booster      - Process: 6-Stage Treatment  |
|  - Active Sensors: 92 Features       - Active Sensors: 52 Features |
|  - Normal Historian: 14 Days (1 Hz)  - Train Pool: 68,000 Rows     |
|  - Role: Masked SSL Pretraining      - Role: Few-Shot & Attack Eval|
+--------------------------------------------------------------------+
```

### 4.2 Source Domain: WADI A2 (`WaDi.A2_19 Nov 2019`)
- **Physical Scope:** Scale-down municipal water distribution testbed consisting of elevated supply reservoirs, gravity consumer tanks, motorized valves, and booster pumps.
- **Data Ingestion (`src/orbit/data/loading.py`):** Loads `WADI_14days_new.csv` (normal telemetry) and `WADI_attackdataLABLE.csv`. Four entirely null columns (`2_LS_001_AL`, `2_LS_002_AL`, `2_P_001_STATUS`, `2_P_002_STATUS`) and 31 constant training columns are removed, leaving **$D_{\text{src}} = 92$ active features** recorded in `data/processed/wadi/pipeline_metadata.json`.
- **Pretraining Role:** Used solely for unsupervised masked temporal pretraining (`experiments/run_masked_pretraining.py`).

### 4.3 Target Domain: SWaT A8 (`SWaT.A8_June 2021/For Mark`)
- **Physical Scope:** Six-stage operational water purification facility covering Raw Water Intake (P1), Chemical Dosing (P2), Ultrafiltration (P3), UV Dechlorination (P4), Reverse Osmosis (P5), and Backwash (P6).
- **Telemetry Partitions:** 36 daily historian CSV files spanning June–July 2021. Files prior to July 12, 2021 supply normal operation (`68,000` training timestamps and `17,001` validation timestamps in the full-data baseline split); files from July 12 onwards supply `31,992` test timestamps containing annotated cyber-physical attacks (`test_anomaly_ratio = 0.0582`).
- **Active Features:** Out of raw instrumentation and plant columns, 19 constant columns are dropped during full-data preprocessing, leaving **$D_{\text{tgt}} = 52$ active features** recorded in `data/processed/swat/pipeline_metadata.json`.

*Scientific Scope Limitation:* Both WADI and SWaT are cyber-physical water testbeds operating indoors under controlled test routines. Positive transfer results within water infrastructure do not establish universal generalization to unrelated industrial domains outside water treatment and distribution.

---

## 5. ORBIT Methodology

The ORBIT pipeline implements ten deterministic stages engineered to eliminate target data leakage and align calibration and evaluation scales.

```
+--------------------------------------------------------------------+
|                    ORBIT TEN-STAGE METHODOLOGY                     |
|                                                                    |
|  [1. Raw Timeline Split]   -->  [2. Constant Feature Pruning]      |
|           |                                 |                      |
|           v                                 v                      |
|  [4. Train-Only Scaling]   <--  [3. Train-Only Median Imputation]  |
|           |                                                        |
|           v                                                        |
|  [5. Sliding Windows]      -->  [6. Hybrid Masked Pretraining]     |
|                                             |                      |
|                                             v                      |
|  [8. Cal Split Threshold]  <--  [7. Adapter Parameter Adaptation]  |
|           |                                                        |
|           v                                                        |
|  [9. Timestamp Scoring]    -->  [10. Kuhn-Munkres Event Matching]  |
+--------------------------------------------------------------------+
```

### 5.1 Stage 1: Raw-Timeline Budget Partitioning
Implemented in [`partition_raw_timeline_budget()`](file:///f:/ORBIT_Dataset/src/orbit/data/preprocessing.py) and orchestrated by [`allocate_raw_target_budget()`](file:///f:/ORBIT_Dataset/src/orbit/adaptation/transfer.py#L56), budget slicing operates on the un-normalized raw normal target array $X \in \mathbb{R}^{T_{\text{avail}} \times D_{\text{raw}}}$ prior to imputation, constant-column filtering, scaling, or windowing.

For target budget percentage $B \in \{0.0, 1.0, 5.0, 10.0, 100.0\}$, the total budgeted continuous timestamps under the `strict_inclusive` ceiling is $T_{\text{budget}} = \lfloor T_{\text{avail}} \cdot (B / 100.0) \rfloor$:

1. **Disjoint Chronological Slicing:** Raw slices are bounded strictly by $T_{\text{budget}}$ before any preprocessing or window extraction.
2. **Physical Embargo Separation:** Slices are separated by physical **embargo gaps** of length $T_{\text{embargo}} \ge L$ ($L = 128$ timesteps) so no sliding window near a boundary shares observations across partitions:
   - When $T_{\text{budget}}$ supports a 3-way split ($B \in \{5\%, 10\%, 100\%\}$), two embargo gaps ($2 \times 128 = 256$ rows) separate `train`, `val`, and `cal`.
   - When $T_{\text{budget}}$ is too small for 3 splits with validation windows (e.g., $B = 1\%$ yielding 680 rows), a 2-way split allocates `train` ($386$ rows, 9 windows) and `cal` ($166$ rows, 2 windows) separated by one 128-row embargo gap, with `val = 0`.

### 5.2 Stage 2 & Stage 3: Train-Only Constant Filtering and Imputation
Sensors with near-zero variance across the allocated `train` partition ($\sigma_j < 10^{-8}$) are identified exclusively on `train` and dropped consistently across `val`, `cal`, and `test`. Missing or coerced non-numeric SCADA strings (`NaN`) are imputed using the column-wise median of the `train` slice (`IndustrialScaler`).

### 5.3 Stage 4: Train-Only Feature Scaling
`IndustrialScaler` (`src/orbit/data/preprocessing.py`) supports both `"standard"` (z-score standardization, configured by default in `configs/data_config.yaml` and `experiments/`) and `"robust"` (median/IQR scaling):
$$z_{t, j} = \frac{x_{t, j} - \mu_{\text{train}, j}}{\sigma_{\text{train}, j} + \epsilon}$$
Scaling statistics are fit strictly on the raw `train` slice and applied deterministically to `val`, `cal`, and lazily loaded `test` telemetry.

### 5.4 Stage 5: Sliding-Window Extraction
Normalized telemetry is unfolded into overlapping tensor sequences $W_k \in \mathbb{R}^{L \times F}$ with window length $L = 128$ and stride $S = 32$ (`SlidingWindowDataset`, `src/orbit/data/windowing.py`):
$$W_k = Z[k \cdot S : k \cdot S + L, :]$$

### 5.5 Stage 6: Hybrid Masked Temporal Pretraining
On source telemetry (WADI, $D_{\text{src}} = 92$), `MaskGenerator` (`src/orbit/models/orbit.py`) produces binary corruption masks $M \in \{0, 1\}^{B \times L \times F}$ with masking ratio $r_{\text{mask}} = 0.20$. Under the `HYBRID` strategy, contiguous temporal blocks of length $[4, 16]$ timesteps are masked across random subsets of sensors per window. `MaskedTransformerAutoencoder` reconstructs $\hat{X} = \mathcal{F}_{\theta}(X \odot (1 - M))$ and minimizes MSE strictly over masked coordinates:
$$\mathcal{L}_{\text{pretrain}}(\theta) = \frac{\sum_{b, t, f} M_{b, t, f} \cdot (X_{b, t, f} - \hat{X}_{b, t, f})^2}{\sum_{b, t, f} M_{b, t, f} + \epsilon}$$

### 5.6 Stage 7: Parameter-Efficient Bottleneck Adaptation
To adapt to target telemetry ($D_{\text{tgt}} = 52$), `AdaptedTransformerModel` (`src/orbit/adaptation/adapter.py`) loads the pretrained encoder backbone and freezes all encoder layers ($\nabla_{\Theta_{\text{enc}}} \mathcal{L} = 0$). Target-specific `DomainInputProjection` ($52 \to 64$), `DomainReconstructionHead` ($64 \to 52$), and per-layer `TemporalAdapterLayer` modules ($d_{\text{adapter}} = 16$) are updated:
$$\mathcal{A}_{\phi}(h) = h + s \cdot W_{\text{up}}\big(\text{GELU}(W_{\text{down}}\,\text{LayerNorm}(h) + b_{\text{down}})\big) + b_{\text{up}}$$
with $W_{\text{up}}$ zero-initialized so each adapter starts near the exact identity transform.

### 5.7 Stage 8: Calibration Threshold Selection
Using normal target calibration windows $X_{\text{cal}}$, `AnomalyEvaluator` (`src/orbit/evaluation/evaluator.py`) reconstructs continuous timestamp-level error scores with the exact same aggregation (`mean` or `max`) used at test time, then selects threshold $\theta$ via `select_validation_threshold()` (`src/orbit/evaluation/metrics.py`):
- **Percentile (default):** $\theta = \text{Percentile}(S_{\text{cal}}, 99.0)$
- **Mean-Std:** $\theta = \mu_{\text{cal}} + k \cdot \sigma_{\text{cal}}$
- **Max:** $\theta = \max(S_{\text{cal}})$

Test telemetry and labels remain isolated (`prepare_test_dataset()`) until training and calibration complete.

### 5.8 Stage 9: Continuous Timestamp Reconstruction Scoring
For each window $i$ starting at sample $i \cdot S$, per-step error $e_{i, t} = \frac{1}{F} \sum_{f=1}^F (x_{i, t, f} - \hat{x}_{i, t, f})^2$ is projected back to global timeline index $k = i \cdot S + t$ and aggregated via arithmetic mean (or max) across all covering windows. Trailing uncovered timesteps ($k \ge (W - 1)S + L$) are excluded via `coverage_mask`.

### 5.9 Stage 10: Optimal Bipartite Event Matching & Timestamp Metrics
`compute_event_metrics()` (`src/orbit/evaluation/metrics.py`) extracts contiguous ground-truth events $E_{\text{gt}}$ and predicted alarm episodes $E_{\text{pred}}$, then executes **Kuhn-Munkres optimal one-to-one bipartite matching** via `scipy.optimize.linear_sum_assignment` using augmented weights $W'_{g, p} = M + W_{g, p}$ (prioritizing maximum event recall first, overlap second). Unmatched alarms count strictly as $FP_{\text{event}}$. Both unadjusted timestamp metrics (AUROC, PR-AUC, F1, Precision, Recall) and point-adjusted metrics are reported side-by-side.

---

## 6. Model Architecture

### 6.1 Adapted Transformer Specification
Figure 1 shows the end-to-end tensor path through `AdaptedTransformerModel`, and Table 1 lists exact PyTorch parameter counts verified on the live codebase (`d_model=64`, `nhead=4`, `num_layers=3`, `dim_feedforward=256`, `d_adapter=16`, `target_dim=52`).

```
+--------------------------------------------------------------------+
|          FIGURE 1: ORBIT ADAPTED TRANSFORMER ARCHITECTURE          |
|                                                                    |
|  Target Input X [B, L=128, F_tgt=52]                               |
|        |                                                           |
|        v                                                           |
|  DomainInputProjection [Linear(52->64) + LayerNorm]   [TRAINABLE]  |
|        |                                                           |
|        v                                                           |
|  Sinusoidal PositionalEncoding [B, 128, 64]           [FIXED]      |
|        |                                                           |
|  +-----v---------------------------------------------------------+ |
|  | ENCODER BLOCK + ADAPTER (x3 Layers)                           | |
|  |   * Pre-LN Multi-Head Attention (nhead=4, d_model=64) [FROZEN]| |
|  |   * Pre-LN Feed-Forward Block (d_ff=256, GELU)        [FROZEN]| |
|  |   * TemporalAdapterLayer: LayerNorm -> Linear(64->16)         | |
|  |       -> GELU -> Linear(16->64) + Residual        [TRAINABLE] | |
|  +-----|---------------------------------------------------------+ |
|        | (plus final encoder LayerNorm)                            |
|        v                                                           |
|  DomainReconstructionHead [Linear(64->52)]            [TRAINABLE]  |
|        |                                                           |
|        v                                                           |
|  Reconstructed Telemetry X_hat [B, L=128, 52]                      |
+--------------------------------------------------------------------+
```

#### Table 1: Verified Layer-by-Layer Parameter Counts (`target_dim = 52`)

| Module Component | Input Shape | Output Shape | Parameter Count | Adapter-Mode State |
| :--- | :--- | :--- | :---: | :---: |
| **Target Input Projection (`Linear + LayerNorm`)** | `[B, 128, 52]` | `[B, 128, 64]` | 3,520 | Trainable |
| **Positional Encoding (`Sinusoidal Buffer`)** | `[B, 128, 64]` | `[B, 128, 64]` | 0 | Fixed |
| **Encoder Layer 1 (`MHA + FFN + 2x LayerNorm`)** | `[B, 128, 64]` | `[B, 128, 64]` | 49,984 | Frozen |
| **Adapter Layer 1 (`LayerNorm`, `64->16->64`)** | `[B, 128, 64]` | `[B, 128, 64]` | 2,256 | Trainable |
| **Encoder Layer 2 (`MHA + FFN + 2x LayerNorm`)** | `[B, 128, 64]` | `[B, 128, 64]` | 49,984 | Frozen |
| **Adapter Layer 2 (`LayerNorm`, `64->16->64`)** | `[B, 128, 64]` | `[B, 128, 64]` | 2,256 | Trainable |
| **Encoder Layer 3 (`MHA + FFN + 2x LayerNorm`)** | `[B, 128, 64]` | `[B, 128, 64]` | 49,984 | Frozen |
| **Adapter Layer 3 (`LayerNorm`, `64->16->64`)** | `[B, 128, 64]` | `[B, 128, 64]` | 2,256 | Trainable |
| **Final Encoder LayerNorm** | `[B, 128, 64]` | `[B, 128, 64]` | 128 | Frozen |
| **Target Reconstruction Head (`Linear 64->52`)** | `[B, 128, 64]` | `[B, 128, 52]` | 3,380 | Trainable |
| **Total Architecture Parameters** | — | — | **163,748** | **100%** |
| **Frozen Backbone Parameters** | — | — | **150,080** | **91.65%** |
| **Trainable Adaptation Parameters** | — | — | **13,668** | **8.35%** |

### 6.2 Control Architectures
- **LSTM Autoencoder (`src/orbit/models/lstm_autoencoder.py`):** 2-layer stacked LSTM encoder and decoder (`hidden_dim=64`, `latent_dim=32`), totaling **129,428 parameters** at `input_dim=52`.
- **Scratch Transformer Autoencoder (`src/orbit/models/temporal_encoder.py`):** 3-layer Pre-LN Transformer without adapter layers (`d_model=64`, `nhead=4`, `dim_feedforward=256`), totaling **156,980 parameters** at `input_dim=52`.
- **Full Fine-Tuning (`AdaptationMode.FULL_FINETUNE`):** Identical `AdaptedTransformerModel` topology (`163,748` parameters) with all parameters unlocked during target training.

---

## 7. Development and Implementation Progress

### 7.1 Chronological Development Narrative
1. **Stage 1 — Data Pipeline & In-Domain Baselines:** Built WADI/SWaT historian loaders (`loading.py`), preprocessing scalers (`preprocessing.py`), sliding-window datasets (`windowing.py`), and baseline trainers (`run_lstm_baseline.py`, `run_transformer_baseline.py`).
2. **Stage 2 — Masked Temporal Pretraining on WADI:** Implemented `MaskGenerator` (`HYBRID`, 20% ratio) and `MaskedTransformerAutoencoder`. Source pretraining ran on WADI (`input_dim=92`) for **6 epochs** (`batch_size=128`, `lr=0.001`), reducing masked validation MSE from `0.3735` (epoch 1) to `0.1894` (epoch 6) and saving `best_pretrain_model.pt` and `pretrained_backbone.pt`.
3. **Stage 3 — Residual Adapters & Initial Transfer Exploration:** Implemented `TemporalAdapterLayer` and ran initial prototype transfer experiments on SWaT.
4. **Stage 4 — Audit Discovery of Methodological Defects:** Independent audits identified six critical defects in early runs:
   - *Preprocessing Leakage & Boundary Overlap:* `TelemetryPipeline.run()` fit imputation, constant-column removal, and `IndustrialScaler` across all `68,000` target normal rows before slicing few-shot budgets, and window slicing lacked embargo gaps.
   - *Scale & Metric Distortion:* Window-mean thresholds were applied to per-step scores, and event metrics permitted many-to-one episode inflation.
   - *Unsafe Zero-Shot Fallback:* 0% runs evaluated randomly initialized frozen target projections on mismatched dimensions (`92 -> 52`).
5. **Stage 5 — Methodological Audit and Pipeline Hardening:** Implemented `partition_raw_timeline_budget()` and `allocate_raw_target_budget()` enforcing raw chronological partitioning, train-only preprocessing, physical embargo gaps ($\ge 128$), lazy test loading, Kuhn-Munkres optimal bipartite matching, strict zero-shot dimension guards, quarantine of pre-audit outputs into `results/transfer_experiments/wadi_to_swat/legacy_unverified/`, and expansion of the automated test suite to 60 passing unit and integration tests.

---

## 8. Current Experimental Design

### 8.1 Controlled Benchmark Grid
The benchmark runner (`experiments/run_transfer_experiments.py`) evaluates 4 model variants across 4 non-zero budgets plus 1 strict zero-shot check at 0% (**17 experimental conditions per seed**):
- **Target Budgets:** `0.0%`, `1.0%`, `5.0%`, `10.0%`, `100.0%`.
- **Seeds:** 3 seeds configured by default in `configs/transfer_config.yaml` (`[42, 43, 44]`); 5 seeds specified by `RESEARCH_PROTOCOL.md` (`[42, 123, 456, 789, 1011]`).

#### Table 2: Exact Raw-Timeline Partition Counts (`SWaT T_avail = 68,000`, `L = 128`, `S = 32`)

| Budget (%) | Total Rows | Train Rows (Win) | Val Rows (Win) | Cal Rows (Win) | Total Embargo Rows |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0% (Zero-Shot)** | 0 | 0 (0) | 0 (0) | 0 (0) | 0 |
| **1.0% (Few-Shot)** | 680 | 386 (9) | 0 (0) | 166 (2) | 128 (1 gap) |
| **5.0%** | 3,400 | 2,200 (65) | 471 (11) | 473 (11) | 256 (2 gaps) |
| **10.0%** | 6,800 | 4,580 (140) | 981 (27) | 983 (27) | 256 (2 gaps) |
| **100.0% (Full Normal)** | 68,000 | 47,420 (1,478) | 10,161 (314) | 10,163 (314) | 256 (2 gaps) |

---

## 9. Experimental Progress and Available Findings

Table 3 classifies every experiment artifact currently on disk by strict provenance status. Historical runs generated prior to pipeline hardening are quarantined and **cannot be cited as post-repair benchmark evidence**.

#### Table 3: Experiment Artifact Inventory & Provenance Status

| Artifact / Condition | Dataset | Model | Key Observed Output | Provenance Status | Artifact Location |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Source Masked Pretraining (WADI)** | WADI A2 | `ORBITPretrainer` | 6 epochs; val MSE `0.3735 -> 0.1894`; enriched backbone exported (`thresh=1.3766`) | **Verified Artifact** | `results/pretraining/wadi/` |
| **Source Masked Pretraining (SWaT)** | SWaT A8 | `ORBITPretrainer` | 6 epochs; val MSE `0.4205 -> 0.1940`; enriched backbone exported (`thresh=1.0596`) | **Verified Artifact** | `results/pretraining/swat/` |
| **Post-Repair LSTM Baseline** | SWaT A8 | `LSTMAutoencoder` | 10 epochs; Timestamp AUROC `0.5950`, PR-AUC `0.0199`, Event-F1 `0.0759` (3/14) | **Verified Post-Repair** | `results/lstm_baseline/swat/` |
| **Post-Repair Trans. Baseline** | SWaT A8 | `TransformerAutoencoder` | 10 epochs; Timestamp AUROC `0.5455`, PR-AUC `0.0199`, Event-F1 `0.1509` (4/14) | **Verified Post-Repair** | `results/transformer_baseline/swat/` |
| **Post-Repair LSTM Baseline** | WADI A2 | `LSTMAutoencoder` | 6 epochs; Timestamp AUROC `0.6196`, PR-AUC `0.0987`, F1 `0.1115`, Event-F1 `0.0791` (7/14) | **Verified Post-Repair** | `results/lstm_baseline/wadi/` |
| **Post-Repair Trans. Baseline** | WADI A2 | `TransformerAutoencoder` | 6 epochs; Timestamp AUROC `0.6656`, PR-AUC `0.2130`, F1 `0.2139`, Event-F1 `0.0390` (9/14) | **Verified Post-Repair** | `results/transformer_baseline/wadi/` |
| **Legacy Transfer Runs (0–100%)** | WADI $\to$ SWaT | Adapter / Scratch / FT | Pre-audit window-level runs | **Quarantined** | `results/transfer_experiments/wadi_to_swat/legacy_unverified/` |
| **Repaired 5-Seed Transfer (`mean`)** | WADI $\to$ SWaT | 4 Models $\times$ 5 Budgets | 5 seeds (`42,123,456,789,1011`), 17 conditions; 10% Adapter AUROC `0.8333 ± 0.0114` | **Verified Post-Repair** | `results/transfer_experiments/wadi_to_swat_repaired/` |
| **5-Seed Feature-Median Ablation** | WADI $\to$ SWaT | 4 Models $\times$ 4 Budgets | 5 seeds; `10%` Adapter AUROC `0.7540 ± 0.0596`; `100%` recovers to `0.7246–0.7773` | **Verified Post-Repair** | `results/transfer_experiments/wadi_to_swat_median/` |
| **5-Seed Modality-Adapter Ablation** | WADI $\to$ SWaT | `ModalityGrouped` Adapter | 5 seeds; `10%` AUROC `0.8144 ± 0.0103`, PR-AUC `0.1771 ± 0.0904`, F1 `0.0480` | **Verified Post-Repair** | `results/transfer_experiments/wadi_to_swat_modality_adapter/` |
| **3-Seed Reverse Transfer** | SWaT $\to$ WADI | 4 Models $\times$ 4 Budgets | 3 seeds (`42,123,456`); 0% `UNAVAILABLE`; 5% Adapter `0.6948 ± 0.0095`; 10% Adapter `0.6937 ± 0.0033` | **Verified Post-Repair** | `results/transfer_experiments/swat_to_wadi/` |

> **Quarantine Notice:** All metrics under `legacy_unverified/` and pre-repair baseline folders reflect window-level or leaky preprocessing setups and are retained exclusively for audit transparency.

### 9.1 Verified Multi-Seed Empirical Summary, Ablations & Bidirectional Transfer

Full statistical analyses (`mean ± std`, 95% bootstrap CI, paired Wilcoxon tests) are recorded under `results/transfer_experiments/*/statistical_analysis.md` and visualized in `ORBIT_RESEARCH_PROGRESS_REPORT/figures/`:

- **10% Few-Shot Forward Transfer (`WADI -> SWaT`, `8,500` raw rows):** `Pretrained + Adapter` achieves `0.8333 ± 0.0114` Timestamp AUROC and `0.2533 ± 0.0789` PR-AUC, significantly outperforming `LSTM Autoencoder` (`0.7806 ± 0.0139` AUROC, one-sided Wilcoxon $p = 0.0312$) while training only `8.27%` of parameters, and edging out `Scratch Transformer` (`0.8297 ± 0.0117`, $\Delta = +0.0036$, $p = 0.5000$) and `Full Fine-Tune` (`0.8267 ± 0.0087`, $\Delta = +0.0066$, $p = 0.0625$).
- **Regime-Drift Diagnostics & Feature-Median Scoring (`wadi_to_swat_median/`):** Channel-wise diagnostics revealed two mechanisms behind `mean` aggregation instability: (a) quasi-constant tags (`FIT602`, `DPIT301`) passing `1e-8` variance filtering in short `1%/5%` prefixes cause z-score clipping (`±10`), and (b) multi-week July sensor baseline drift (e.g., `AIT502`, `P101`, `MV201`) dominates channel-mean MSE across all test windows at `100%`. Switching `AnomalyEvaluator` to `feature_aggregation="median"` without test leakage recovers `100%` Timestamp AUROC across every model (`LSTM` `0.6481 -> 0.7698`, `Scratch` `0.5694 -> 0.7246`, `Adapter` `0.5862 -> 0.7259`, `Full FT` `0.5767 -> 0.7773`), while `Pretrained + Adapter` significantly outperforms `LSTM Autoencoder` across `1%`, `5%`, and `10%` (`p = 0.0312` one-sided). However, median aggregation trades off `10%` peak discrimination (`0.8333 -> 0.7540`) because attacks affecting only a small sensor subset are attenuated by the channel median.
- **Modality-Grouped Projections (`wadi_to_swat_modality_adapter/`):** Evaluating `ModalityGroupedInputProjection` / `ModalityGroupedReconstructionHead` (`--use-modality-grouping`, grouping `flow`, `level`, `pressure`, `analytical`, `actuator`, `other` tags) across 5 seeds yields `0.5064 ± 0.0322` (`1%`), `0.4913 ± 0.0195` (`5%`), `0.8144 ± 0.0103` (`10%`, F1 `0.0480`), and `0.5796 ± 0.0134` (`100%`) Timestamp AUROC, performing slightly below ungrouped linear projections (`0.8333` at `10%`) due to reduced cross-modality mixing capacity prior to attention.
- **Bidirectional Reverse Transfer (`SWaT -> WADI`, `swat_to_wadi/`, `n = 3` seeds `[42, 123, 456]`):** `0%` Strict Zero-Shot is `UNAVAILABLE` (`52 -> 123` unmapped schemas). On raw WADI budgets, `LSTM Autoencoder` leads at `1%` (`0.6330 ± 0.0031` AUROC) and `5%` (`0.7125 ± 0.0028`), whereas Transformer variants (`Scratch` `0.6968 ± 0.0100`, `Full FT` `0.6968 ± 0.0049`, `Adapter` `0.6937 ± 0.0033`) slightly edge `LSTM` (`0.6810 ± 0.0185`) at `10%`, with Adapter attaining the highest `10%` Timestamp F1 (`0.2272 ± 0.0051`). None of the `SWaT -> WADI` Transformer comparisons reach paired significance at $n=3$ ($p \ge 0.125$).

---

## 10. Technical Verification and Testing

The automated test suite was executed in the Python 3.13.17 `.venv` (`PyTorch 2.15.0+cpu`) via `.\.venv\Scripts\pytest.exe -v`, passing **72 tests across 12 test modules**.

#### Table 4: Automated Test Suite Execution Breakdown

| Test Module | Collected / Passed | Verification Coverage Scope |
| :--- | :---: | :--- |
| `tests/test_adaptation.py` | 13 / 13 | `TemporalAdapterLayer`, backbone freezing, tensor boolean guards, checkpoint roundtrips, zero-shot mapping & permutation rejection |
| `tests/test_config.py` | 7 / 7 | Dataset path resolution (`swat`, `wadi`), YAML loading, architecture and source-dataset checkpoint compatibility |
| `tests/test_data_budgets.py` | 6 / 6 | Strict-inclusive raw ceilings, single-window boundaries, disjoint embargo gaps, test-label isolation |
| `tests/test_data_pipeline.py` | 6 / 6 | Chronological splits, median imputation, constant-column filtering, zero-leakage `IndustrialScaler` fitting |
| `tests/test_evaluation_timestamps.py` | 9 / 9 | Continuous timestamp score reconstruction (`mean`/`max`), `median`/`trimmed_mean` feature aggregation, threshold scale alignment, Kuhn-Munkres optimal matching |
| `tests/test_lstm_baseline.py` | 4 / 4 | `LSTMAutoencoder` tensor shapes, error reduction, trainer/evaluator integration |
| `tests/test_masked_pretraining.py` | 5 / 5 | `MaskGenerator` (`block_time`, `random_token`, `hybrid`), masked-only MSE loss, backbone provenance export |
| `tests/test_modality.py` | 2 / 2 | Physical tag modality inference and `ModalityGroupedInputProjection` / `AdaptedTransformerModel` forward checks |
| `tests/test_smoke_transfer.py` | 1 / 1 | End-to-end synthetic transfer sanity pipeline |
| `tests/test_trainer.py` | 2 / 2 | Terminal no-validation policy (`no_val_policy="terminal"`) and best-epoch restoration |
| `tests/test_transfer_runner.py` | 13 / 13 | CLI/YAML precedence, 1% 2-way SWaT split (`386`/`166`), calibration isolation, shared zero-shot, heterogeneous rejection, modality & aggregation flags |
| `tests/test_transformer_baseline.py` | 4 / 4 | Domain projections, positional encodings, `TransformerAutoencoder` forward/training |
| **Total Test Suite** | **72 / 72** | **100% Passing (10.58s; CPU environment)** |

---

## 11. Current Challenges and Open Research Questions

#### Table 5: Open Technical Issues and Scientific Limitations Register

| Issue ID | Severity | Source Code Evidence | Technical Observation & Proposed Resolution |
| :---: | :---: | :--- | :--- |
| **ISSUE-A** | **HIGH** | `results/pretraining/wadi/pretrained_backbone.pt`; `src/orbit/adaptation/adapter.py` | **Zero-Shot Checkpoint Completeness:** `pretrained_backbone.pt` stores only encoder and positional weights (`['transformer_encoder', 'pos_encoder', 'd_model', 'num_layers']`), omitting `source_dim`, `input_projection`, `recon_head`, `normalization_stats`, and `validation_threshold`. Heterogeneous WADI-to-SWaT (`92 -> 52`) zero-shot requires explicit sensor correspondence mapping; even shared-schema zero-shot requires bundling full metadata during backbone export. |
| **ISSUE-B** | **MEDIUM** | `src/orbit/adaptation/transfer.py`; `experiments/run_transfer_experiments.py` | **1% Budget Calibration Sample Variance:** At 1% SWaT (`680` rows), after 386 training rows and a 128-row embargo gap, calibration receives `166` rows = **exactly 2 overlapping windows** ($L=128, S=32$). Estimating a 99th-percentile threshold from 2 windows exhibits high variance; sensitivity curves across percentiles should accompany point estimates. |
| **ISSUE-C** | **HIGH** | `src/orbit/training/trainer.py` (L127–L159) | **No-Validation Checkpoint Selection:** When `val_loader is None` (such as 1% budget), `ModelTrainer.fit()` sets `target_eval_loss = train_loss`, steps `ReduceLROnPlateau` on `train_loss`, and saves `best_model.pt` whenever `train_loss` drops—risking overfitted weights rather than terminal-epoch weights under fixed epochs. |
| **ISSUE-D** | **LOW** | `src/orbit/adaptation/transfer.py` | **Dual Budget Helper Coexistence:** Legacy window-level `allocate_target_budget()` remains in `transfer.py` alongside canonical `allocate_raw_target_budget()` for legacy tests; adding formal deprecation warnings removes accidental misuse risk. |
| **ISSUE-E** | **MEDIUM** | `src/orbit/adaptation/adapter.py` | **Domain Projection Re-Initialization:** Target projection (`52->64`) and reconstruction head (`64->52`) are freshly initialized rather than transferred, requiring target samples to learn channel reconstructions. |
| **ISSUE-F** | **MEDIUM** | `src/orbit/evaluation/metrics.py` | **Metric Interpretation Consistency:** Both unadjusted timestamp F1 and point-adjusted F1 are computed; because long SWaT attacks inflate point-adjusted metrics, primary scientific claims must prioritize unadjusted timestamp metrics and Kuhn-Munkres event F1. |
| **ISSUE-G** | **RESOLVED** | `configs/transfer_config.yaml` vs `RESEARCH_PROTOCOL.md` | **Seed List Alignment:** `configs/transfer_config.yaml` and benchmark execution now standardize on the 5 protocol seeds `[42, 123, 456, 789, 1011]`. |
| **ISSUE-H** | **RESOLVED** | `experiments/run_transfer_experiments.py` | **Multi-Seed Real-Data Execution:** 5-seed forward transfer (`mean`, `median`, and `modality-grouped`), 3-seed reverse transfer (`SWaT -> WADI`), and post-repair baselines have been executed on CPU. |

---

## 12. Threats to Validity

- **Internal Validity:** Calibrating a 99th-percentile threshold on 166 timestamps (2 windows at 1% budget) introduces high variance. Furthermore, while a 128-second embargo gap eliminates sliding-window observation overlap, slow chemical or tank-residence processes in SWaT can exhibit temporal autocorrelation spanning several minutes.
- **External Validity:** Both WADI and SWaT are scaled indoor water-infrastructure research testbeds operating under synthetic fault scripts. Evaluation is restricted exclusively to physical water-infrastructure historian telemetry; cross-facility findings cannot be extrapolated to unrelated industrial sectors.
- **Construct Validity:** Unadjusted timestamp F1 can under-credit detectors during delayed attack onset, whereas point-adjusted F1 over-credits sparse triggers. Reporting AUROC, PR-AUC, unadjusted timestamp F1, and optimal one-to-one Kuhn-Munkres event F1 jointly guards against metric distortion.

---

## 13. Future Research Roadmap

```
+--------------------------------------------------------------------+
|                     SIX-PHASE RESEARCH ROADMAP                     |
|                                                                    |
|  [Phase 1: Protocol Hardening]  --> Fix Issue C & checkpoint meta. |
|               |                                                    |
|               v                                                    |
|  [Phase 2: Benchmark Execution] --> 5-seed real SWaT runs.         |
|               |                                                    |
|               v                                                    |
|  [Phase 3: Statistical Analysis]--> Q4 2026: CIs & significance.   |
|               |                                                    |
|               v                                                    |
|  [Phase 4: Physical Priors]     --> Group-wise sensor adapters.    |
|               |                                                    |
|               v                                                    |
|  [Phase 5: Bidirectional Eval]  --> Reverse transfer (SWaT -> WADI)|
|               |                                                    |
|               v                                                    |
|  [Phase 6: Paper & Artifacts]   --> Final thesis / benchmark repo. |
+--------------------------------------------------------------------+
```

- **Phase 1: Protocol & Checkpoint Stabilization (Immediate):** Resolve Issue C (terminal checkpoint policy when `val_loader is None`), bundle `source_dim`, projections, and calibration threshold into exported backbone artifacts (Issue A), and align `configs/transfer_config.yaml` with the 5-seed specification in `RESEARCH_PROTOCOL.md`.
- **Phase 2: Full Multi-Seed Real-Data Benchmark (Q4 2026):** Execute `experiments/run_transfer_experiments.py` across all 5 seeds (`42, 123, 456, 789, 1011`) and all budgets (`0%, 1%, 5%, 10%, 100%`) on SWaT A8.
- **Phase 3: Statistical Analysis (Q4 2026):** Compute mean, standard deviation, bootstrap confidence intervals, and paired Wilcoxon tests to formally test Hypotheses 1 and 2.
- **Phase 4: Architectural Extensions (Q1 2027):** Investigate physical modality-grouped sensor adapters (Flow, Level, Pressure, Chemical) and physics-informed mass-balance penalties.
- **Phase 5: Bidirectional Physical Process Validation (Q2 2027):** Evaluate reverse cross-facility transfer (`SWaT -> WADI`) on physical historian telemetry.
- **Phase 6: Final Reporting & Reproducible Artifacts (Q2 2027):** Compile verified empirical tables, complete reproducibility documentation, and prepare final academic submission.

---

## 14. Current Project Status

#### Table 6: Subsystem Readiness and Verification Status

| Subsystem Component | State | Verification Evidence | Readiness Status |
| :--- | :---: | :--- | :--- |
| **Data Ingestion (`loading.py`, `schema.py`)** | Complete | Verified on WADI A2 & SWaT A8 | **RESEARCH READY** |
| **Raw Timeline Budget Partitioner (`transfer.py`)** | Complete | 72/72 tests (`test_data_budgets.py`) | **RESEARCH READY** |
| **Train-Only Preprocessing (`preprocessing.py`)** | Complete | Zero-leakage unit tests pass | **RESEARCH READY** |
| **Sliding Window Generator (`windowing.py`)** | Complete | Shape & label policy tested | **RESEARCH READY** |
| **LSTM & Scratch Transformer Baselines** | Complete | SWaT & WADI baselines executed | **RESEARCH READY** |
| **Masked SSL Pretraining (`orbit.py`)** | Complete | WADI (`0.1894`) & SWaT (`0.1940`) MSE | **RESEARCH READY** |
| **Residual Bottleneck Adapters (`adapter.py`)** | Complete | Freezing & gradient tests pass | **RESEARCH READY** |
| **Timestamp Scoring & Event Matching (`metrics.py`)**| Complete | `mean`/`median`/`trimmed_mean` & MAD threshold | **RESEARCH READY** |
| **Multi-Seed Transfer CLI (`run_transfer_experiments.py`)**| Complete | 5-seed `WADI->SWaT` + ablations executed | **RESEARCH READY** |
| **Zero-Shot Metadata Export (`checkpoint.py`, `orbit.py`)** | Complete | WADI & SWaT `pretrained_backbone.pt` export full projections, schema, stats & threshold | **RESEARCH READY** |
| **No-Validation Trainer Mode (`trainer.py`)** | Complete | Defaults to `no_val_policy="terminal"` (`terminal_model.pt`) | **RESEARCH READY** |
| **Statistical Analysis & Figures (`experiments/`)** | Complete | `run_statistical_analysis.py` & `fig1–fig4` generated | **RESEARCH READY** |
| **Modality-Grouped Projections (`modality.py`)** | Complete | Unit-tested + 5-seed `WADI->SWaT` benchmarked | **RESEARCH READY** |
| **Reverse Transfer (`SWaT -> WADI`)** | Complete | 3 seeds (`42, 123, 456`) completed & analyzed | **RESEARCH READY** |

---

## 15. Immediate Next Steps

1. **Manuscript & Final Presentation Assembly (Phase 6):** Synthesize verified benchmark tables, `fig1–fig4`, and honest scientific findings (10% adapter regime, median drift trade-off, modality ablation, bidirectional results) into the final thesis/paper deliverable.
2. **Optional Adaptive Calibration Exploration:** Evaluate conformal or rolling drift-aware thresholding to improve operating-point Timestamp F1 without relying on July target data.

---

## 16. Conclusion

The ORBIT framework has established and executed a leakage-free benchmark for self-supervised temporal transfer in industrial physical telemetry. All 72 automated tests pass across 12 modules, and complete multi-seed `WADI -> SWaT` experiments, feature-median regime-drift ablations, modality-grouped adapter ablations, 3-seed `SWaT -> WADI` reverse transfer, and post-repair in-domain baselines are verified on disk.

---

## References

1. J. Goh, S. Adepu, K. N. Junejo, and A. Mathur, "A Dataset to Support Research in the Design of Secure Water Treatment Systems," in *Proc. 11th Int. Conf. Crit. Inf. Infrastruct. Secur. (CRITIS)*, 2016, pp. 88–99.
2. C. M. Ahmed, V. R. Palleti, and A. Mathur, "WADI: A Water Distribution Testbed for Research in the Design of Secure Cyber Physical Systems," in *Proc. 3rd Int. Workshop Cyber-Physical Syst. Secur. (CPS-SPC)*, 2017, pp. 25–36.
3. A. Vaswani et al., "Attention Is All You Need," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 5998–6008.
4. N. Houlsby et al., "Parameter-Efficient Transfer Learning for NLP," in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 2790–2799.
5. J. Audibert, P. Michiardi, F. Guyard, S. Marti, and M. A. Zuluaga, "USAD: UnSupervised Anomaly Detection on Multivariate Time Series," in *Proc. 26th ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2020, pp. 3395–3404.
6. L. Shen, Z. Li, and J. Kwok, "Timeseries Anomaly Detection using Temporal Hierarchical One-Class Network," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 13016–13026.
7. H. Xu et al., "Unsupervised Anomaly Detection via Variational Auto-Encoder for Seasonal KPIs in Web Applications," in *Proc. 2018 World Wide Web Conf. (WWW)*, 2018, pp. 187–196.
8. H. W. Kuhn, "The Hungarian Method for the Assignment Problem," *Nav. Res. Logist. Q.*, vol. 2, no. 1–2, pp. 83–97, 1955.
9. K. He, X. Chen, S. Xie, Y. Li, P. Dollár, and R. Girshick, "Masked Autoencoders Are Scalable Vision Learners," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 16000–16009.

---

## Appendices

### Appendix A: Technical Implementation Inventory
- Configuration & Paths: `src/orbit/config.py`, `configs/data_config.yaml`, `configs/transfer_config.yaml`
- Data Ingestion & Schema: `src/orbit/data/loading.py`, `src/orbit/data/schema.py`
- Preprocessing & Pipeline: `src/orbit/data/preprocessing.py`, `src/orbit/data/pipeline.py`, `src/orbit/data/windowing.py`
- Neural Architectures & Checkpoints: `src/orbit/models/temporal_encoder.py`, `src/orbit/models/lstm_autoencoder.py`, `src/orbit/models/orbit.py`, `src/orbit/models/checkpoint.py`
- Adaptation & Raw Budgets: `src/orbit/adaptation/adapter.py`, `src/orbit/adaptation/transfer.py`
- Training & Evaluation: `src/orbit/training/trainer.py`, `src/orbit/training/pretrain_trainer.py`, `src/orbit/evaluation/evaluator.py`, `src/orbit/evaluation/metrics.py`
- Experiment Runners: `experiments/run_lstm_baseline.py`, `experiments/run_transformer_baseline.py`, `experiments/run_masked_pretraining.py`, `experiments/run_transfer_experiments.py`

### Appendix B: Configuration and Checkpoint Inventory
- Pretrained WADI weights: `results/pretraining/wadi/best_pretrain_model.pt` (`0.1894` masked val MSE), `results/pretraining/wadi/pretrained_backbone.pt` (encoder-only state)
- Baseline checkpoints: `results/lstm_baseline/swat/best_model.pt`, `results/transformer_baseline/swat/best_model.pt`
- Quarantined legacy archive: `results/transfer_experiments/wadi_to_swat/legacy_unverified/`
- Processed metadata: `data/processed/swat/pipeline_metadata.json`, `data/processed/wadi/pipeline_metadata.json`

### Appendix C: Glossary of Technical Terms
- **CPS:** Cyber-Physical System.
- **SCADA:** Supervisory Control and Data Acquisition.
- **PLC:** Programmable Logic Controller.
- **SSL:** Self-Supervised Learning.
- **PA-$F_1$:** Point-Adjusted $F_1$ Score.
- **IoU:** Intersection-over-Union.
- **Kuhn-Munkres Algorithm:** Combinatorial Hungarian algorithm for maximum-weight bipartite graph matching (`scipy.optimize.linear_sum_assignment`).
