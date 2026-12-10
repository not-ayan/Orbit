# ORBIT Research Protocol: Formal Scientific Protocol for Industrial Telemetry Transfer

**Project**: ORBIT (Operational Resilience Benchmark for Industrial Time-Series)  
**Standard**: Formal Scientific Protocol for Few-Shot Industrial Telemetry Transfer  
**Date**: November 3, 2026  
**Version**: 2.0.0 (Research-Grade Audited & Verified)  

---

## 1. Central Research Question & Scope

### 1.1 Research Question
> *“Can self-supervised temporal pretraining on a source industrial system (WADI) improve multivariate time-series anomaly detection when a model adapts to a previously unseen industrial system (SWaT) using only a small amount of target-domain data?”*

### 1.2 Domain Scope Discipline
The initial benchmark datasets evaluated in ORBIT are:
- **WADI (Water Distribution Testbed)**: 92 physical sensors/actuators.
- **SWaT (Secure Water Treatment Testbed)**: 51 physical sensors/actuators.

> **Crucial Scientific Limitation**:  
> Both WADI and SWaT represent complex, cyber-physical water treatment and distribution infrastructures. While transferring between them validates cross-system adaptation between heterogeneous systems with differing dimensions ($92 \to 51$ features), **success on SWaT and WADI must NOT be claimed as universal or cross-industry generalization** (e.g. to aerospace, power grids, chemical refineries, or discrete manufacturing).

---

## 2. Target Data Budget Accounting

To prevent misleading claims in few-shot industrial anomaly detection, ORBIT enforces strict and transparent data budget accounting.

### 2.1 Formal Budget Definitions
Let $T_{\text{normal}}$ denote the total pool of continuous raw normal operating timestamps available in the target domain training split. For a declared target budget $B \in [0.0, 100.0]\%$, the total budgeted continuous raw observation count is:
$$T_{\text{budget}} = \lfloor T_{\text{normal}} \times (B / 100) \rfloor$$

Under ORBIT's `STRICT_INCLUSIVE` protocol, **$T_{\text{budget}}$ is an absolute ceiling on ALL target normal data accessed**. Target data cannot be secretly consumed for hyperparameter tuning, early stopping, or threshold calibration without being charged to the budget.

### 2.2 Chronological Partitioning Rules
Target observations are partitioned strictly in chronological order from the beginning of the normal operating period:
1. **Target Adaptation ($T_{\text{train}}$)**: Allocated $70\%$ of budgeted raw timestamps ($\ge 1$). Used for gradient updates.
2. **Target Validation ($T_{\text{val}}$)**: Allocated $15\%$ of budgeted raw timestamps. Used for early stopping and model checkpoint selection.
   - *Special Case ($T_{\text{budget}} < 4 \cdot \text{window\_size}$)*: When $T_{\text{budget}}$ is too small to yield validation windows (e.g. at $1\%$ budget), no separate validation split is carved out. Training runs for fixed epochs to prevent training data starvation.
3. **Target Calibration ($T_{\text{cal}}$)**: Allocated remaining budgeted timestamps ($\ge 1$). Used strictly for unsupervised anomaly threshold selection.

### 2.3 Raw-Timeline Disjoint Partitioning & Embargo Gaps
To prevent subtle information leakage where overlapping sliding windows share raw physical measurements across split boundaries:
- The target raw timeline is partitioned chronologically into disjoint subsets prior to sliding window generation.
- An **embargo gap** of length $\ge L$ (window sequence length, default 32 or 128) is enforced between `train`, `val`, and `cal` raw partitions:
  $$T_{\text{cal\_start}} \ge T_{\text{train\_end}} + L$$
- No window generated in adaptation can contain any raw physical observations belonging to validation or calibration.
- **Scaler Fitting Policy**: Normalization statistics (means, standard deviations, medians) and constant feature masks are fitted **strictly on the adaptation split**. Unseen validation, calibration, and test intervals are transformed deterministically without refitting.

| Declared Budget | Nominal Target Share | Target Adaptation ($T_{\text{train}}$) | Calibration ($T_{\text{cal}}$) | Embargo Gap |
| :--- | :--- | :--- | :--- | :--- |
| **0% (Zero-Shot)** | 0% | 0 | 0 | None (Requires shared schema or mapping) |
| **1% (Few-Shot)** | 1.0% | 70% of 1% | 30% of 1% | $L$ timestamps |
| **5% (Few-Shot)** | 5.0% | 70% of 5% | 30% of 5% | $L$ timestamps |
| **10% (Few-Shot)** | 10.0% | 70% of 10% | 30% of 10% | $L$ timestamps |
| **100% (Full)** | 100.0% | 70% of 100% | 30% of 100% | $L$ timestamps |

---

## 3. Zero-Shot Definition & Scientific Boundaries

To ensure scientific honesty, ORBIT strictly enforces the formal definition of **zero-shot inference**:

1. **Definition of Valid Zero-Shot Inference**:
   Zero-shot inference means evaluating a pretrained model on the target domain without updating any model parameters on target data ($\Delta \theta = 0$), without tuning target projections, and without using target normal data for threshold calibration (or using an uncalibrated theoretical threshold).
2. **Dimension Incompatibility Rule**:
   When source features $D_{\text{source}} = 92$ and target features $D_{\text{target}} = 51$, direct zero-shot inference without an explicit, domain-engineered sensor mapping matrix is mathematically undefined.
3. **Prohibition of Frozen Random Projections**:
   **A randomly initialized linear projection frozen without training must NEVER be reported as valid zero-shot inference.** Such random projections corrupt the pretrained latent representation and represent noise rather than transfer. The ORBIT framework raises `CheckpointValidationError` whenever uncalibrated zero-shot is attempted across mismatched schemas without an explicit sensor mapping.
4. **Target-Calibrated Inference**:
   If a model uses target normal telemetry to calibrate an anomaly threshold (e.g. 99th percentile), it is designated **target-calibrated inference**, *not* zero-shot inference.

---

## 4. Strict Test-Label Isolation & Zero Leakage

1. **No Target Test Labels in Pre-Evaluation**:
   Target test telemetry ($X_{\text{test}}$) and test labels ($Y_{\text{test}}$) are strictly quarantined until all training, validation, early stopping, and threshold calibration are finalized.
2. **Threshold Selection on Calibration Data Only**:
   The anomaly detection threshold $\theta$ is selected strictly from the reconstruction error distribution of normal calibration data ($X_{\text{cal}}$):
   - **Percentile Threshold**: $\theta = \text{Percentile}(S_{\text{cal}}, 99.0)$
   - **Gaussian / Extreme Value Threshold**: $\theta = \mu_{\text{cal}} + 3\sigma_{\text{cal}}$
   Test labels are NEVER used to optimize or tune the anomaly threshold.

---

## 5. Continuous Timestamp-Level Reconstruction

Sliding window evaluations often introduce evaluation bias by reducing multi-step windows to a single binary label (`ANY` positive policy) and reporting window metrics as point-wise performance. ORBIT resolves this by projecting reconstruction errors back to continuous physical time.

### 5.1 Timestamp Mapping
Given an autoencoder producing reconstructions $\hat{X}_i \in \mathbb{R}^{L \times F}$ for window $i \in [0, W-1]$, the per-timestep squared error across $F$ features is:
$$e_{i, t} = \frac{1}{F} \sum_{f=1}^F (x_{i, t, f} - \hat{x}_{i, t, f})^2, \quad t \in [0, L-1]$$

Each window $i$ begins at sample index $i \cdot S$, where $S$ is stride. For each continuous global timestamp $k \in [0, T-1]$, the aggregated timestamp anomaly score $S_k$ is computed by arithmetic mean over all covering windows:
$$S_k = \frac{\sum_{i \text{ covering } k} e_{i, k - i \cdot S}}{\sum_{i \text{ covering } k} 1}$$

### 5.2 Edge Coverage Handling
Timestamps at the trailing edge not covered by any full window ($k \ge (W-1)S + L$) are explicitly flagged in `coverage_mask`. Evaluation metrics are computed strictly over covered timestamps ($T_{\text{covered}}$), and the coverage fraction ($T_{\text{covered}} / T$) is recorded in the experiment metadata.

---

## 6. Event-Level Anomaly Detection & Optimal Bipartite Matching

In operational industrial SCADA systems, operators respond to alarm incidents rather than isolated 1-second timestamps.

### 6.1 Event Extraction
Contiguous runs of positive ground-truth timestamps ($y_k = 1$) define true anomaly events $E_{\text{gt}} = [t_{\text{start}}, t_{\text{end}}]$. Contiguous runs of alarms ($S_k \ge \theta$) define predicted alarm episodes $E_{\text{pred}} = [t_{\text{start}}, t_{\text{end}}]$.

### 6.2 Globally Optimal Maximum-Cardinality Maximum-Weight Bipartite Matching
To prevent metric distortion and avoid the suboptimality of greedy heuristics:
1. Each ground-truth event $G_i$ can match at most one predicted alarm $P_j$.
2. Each predicted alarm episode $P_j$ can match at most one ground-truth event $G_i$.
3. Matching pairs are assigned via the **Kuhn-Munkres algorithm** (`scipy.optimize.linear_sum_assignment`).
4. To strictly prioritize finding the maximum number of true positive events first, and maximizing overlap second, edge weights are augmented:
   $$W'_{g, p} = \begin{cases} M + W_{g, p} & \text{if } W_{g, p} > 0 \\ 0 & \text{otherwise} \end{cases}$$
   where $M = (V + 1) \cdot \max(W) + 1$, and $V = \max(|E_{\text{gt}}|, |E_{\text{pred}}|)$.
5. Unmatched ground-truth events are recorded as False Negatives ($FN_{\text{event}}$); unmatched predicted alarms are recorded as False Positives ($FP_{\text{event}}$).

$$\text{Event Recall} = \frac{TP_{\text{event}}}{|E_{\text{gt}}|}, \quad \text{Event Precision} = \frac{TP_{\text{event}}}{|E_{\text{pred}}|}$$
$$\text{Event F1} = \frac{2 \cdot \text{Event Precision} \cdot \text{Event Recall}}{\text{Event Precision} + \text{Event Recall}}$$

### 6.3 Point-Adjusted vs Unadjusted Metrics
To ensure clean alignment with time-series literature (e.g. Shen et al. 2020), ORBIT computes and reports both:
- **Unadjusted Timestamp Metrics**: Strictly evaluates point-by-point binary classification against ground-truth labels.
- **Point-Adjusted Metrics**: If any single timestamp in a true anomaly segment is flagged, all timestamps in that segment are credited as detected.
- Both sets of metrics are reported side-by-side in all official summaries and benchmark tables to prevent misleading claims.

---

## 7. Model Architectures & Baseline Controls

All models share identical chronological splits, normalization, window parameters ($L=32$ or $128, S=16$ or $32$), and evaluation procedures:
1. **LSTM Autoencoder Baseline**: 2-layer encoder, 2-layer decoder with latent dimension $D_{\text{latent}}=32$.
2. **Scratch Transformer Baseline**: 3 Pre-LN layers, 4 attention heads, $D_{\text{model}}=64$, feedforward dimension 256. Trained from scratch on the budgeted target data.
3. **ORBIT Pretrained + Adapter**: Pretrained temporal backbone (trained on WADI with 20% block masking). Backbone is frozen; residual bottleneck adapters ($D_{\text{adapter}}=16$, $8.35\%$ trainable parameters) and projection layers adapt to target domain.
4. **ORBIT Full Fine-Tuning**: Pretrained backbone with all parameters updated end-to-end on budgeted target data.

---

## 8. Multi-Seed Replication Protocol

All transfer and few-shot benchmark experiments must be executed across 5 independent random seeds:
- Seed set: `[42, 123, 456, 789, 1011]`
- Results must report individual seed outcomes and aggregate `mean ± standard deviation`.
- No single-seed cherry-picking is permitted in official benchmark tables.
