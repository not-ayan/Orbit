# ORBIT: Research Progress & Explanatory Summary

**Project Title:** Operational Resilience Benchmark for Industrial Time-Series (ORBIT)  
**Authors:**  
- **Ayan Biswas** — CSM25032  
- **Mihir Kumar** — CSM25008  

**Document Purpose:** Concise Explanatory Progress Summary & Presentation Companion  
**Date:** November 2026  
**Status:** Ongoing Academic Research Project  
**Authoritative Workspace:** `F:\ORBIT_Dataset`  
**Accompanying Slide Deck:** `ORBIT_Research_Progress_Presentation.pptx`  

---

## 1. Executive Summary: What is ORBIT?

Critical industrial facilities—such as municipal water treatment plants and water distribution installations—depend on closed-loop Programmable Logic Controllers (PLCs) and Supervisory Control and Data Acquisition (SCADA) telemetry to regulate physical equipment. Detecting physical tampering, cyber-physical attacks, or component degradation from multivariate sensor streams is vital for safety and operational reliability.

However, machine learning anomaly detection models face a fundamental dilemma in industrial plants:
1. **Physical anomalies are rare in normal operations**, and operators cannot safely inject cyber-physical attacks into live municipal facilities to collect supervised training labels.
2. **Every facility has unique sensors and physical piping topologies**, preventing fixed-dimension models trained on one plant from being deployed directly to another.
3. **Newly commissioned facilities face a "cold-start" vulnerability period**, requiring extensive normal telemetry before traditional models can be calibrated.

**The ORBIT Solution:**  
ORBIT investigates whether a deep Temporal Transformer pre-trained on historical physical sensor telemetry from one facility (**WADI**) via **Self-Supervised Learning (SSL)** can learn generalizable physical dynamics (such as mass balance and pump-valve flow correlations) and rapidly adapt to an unseen facility (**SWaT**) using small target-data budgets (`1%` to `10%`).

---

## 2. The Core Research Question & Hypotheses

> *"Can self-supervised temporal pretraining improve multivariate time-series anomaly detection when a model adapts to a previously unseen industrial system using only a small amount of target-domain normal telemetry?"*

We test two formal hypotheses:
- **Hypothesis 1 (Few-Shot Transfer Superiority):** Pretraining on source historian telemetry provides a physical inductive bias. Under small target budgets (`1%`, `5%`, `10%`), the Pretrained Adapted Transformer will outperform an identical Transformer trained from scratch.
- **Hypothesis 2 (Adapter Regularization in Scarcity):** At `1%` target data (`680` timestamps), updating 100% of parameters risks overfitting tiny training slices. Freezing the pretrained encoder backbone and updating lightweight **Residual Bottleneck Adapters** (`8.35%` trainable parameters) regularizes adaptation and outperforms full fine-tuning.

---

## 3. Experimental Setting: Physical Plant Telemetry Only (WADI to SWaT)

ORBIT evaluates cross-facility physical historian transfer between two SUTD iTrust water-infrastructure testbeds (**covering strictly physical PLC/SCADA historian sensor-actuator telemetry**):

```
+--------------------------------------------------------------------+
|            ORBIT CROSS-FACILITY PHYSICAL TELEMETRY SETTING         |
|                                                                    |
|  SOURCE DOMAIN: WaDi.A2 (2019)       TARGET DOMAIN: SWaT.A8 (2021) |
|  Water Distribution Testbed          Secure Water Treatment Plant  |
|  - Process: Reservoir & Booster      - Process: 6-Stage Treatment  |
|  - Active Sensors: 92 Features       - Active Sensors: 52 Features |
|  - Normal Historian: 14 Days (1 Hz)  - Train Pool: 68,000 Rows     |
|  - Role: Masked SSL Pretraining      - Role: Few-Shot Adaptation   |
+--------------------------------------------------------------------+
```

- **WADI A2 (Source):** Captures reservoir, distribution tank, valve, and booster pump physical telemetry across 92 active continuous sensors. Used exclusively for self-supervised pretraining.
- **SWaT A8 (Target):** Captures six-stage water purification telemetry across 52 active sensors/actuators (`68,000` normal training rows, `17,001` baseline validation rows, and `31,992` attack-evaluation test rows).

---

## 4. System Architecture: Decoupled Backbone & Bottleneck Adapters

To bridge sensor schema differences ($D_{\text{src}} = 92 \to D_{\text{tgt}} = 52$), ORBIT decouples facility-specific projections from the shared temporal backbone:

```
+--------------------------------------------------------------------+
|                     DECOUPLED ORBIT ARCHITECTURE                   |
|                                                                    |
|  Target Telemetry: X [Batch B, Window L=128, Target Sensors D=52]  |
|                          |                                         |
|                          v                                         |
|  DomainInputProjection [52 -> 64 + LayerNorm]         [TRAINABLE]  |
|                          |                                         |
|                          v                                         |
|  Sinusoidal Positional Encoding [B, 128, 64]          [FIXED]      |
|                          |                                         |
|  +-----------------------v---------------------------------------+ |
|  | 3x TRANSFORMER ENCODER BLOCKS (FROZEN 91.65% OF WEIGHTS)      | |
|  |   * Pre-LN Multi-Head Self-Attention (4 heads, d_model=64)    | |
|  |   * Pre-LN Feed-Forward Block (d_ff=256, GELU)                | |
|  |   * TemporalAdapterLayer [TRAINABLE]:                         | |
|  |       LayerNorm -> Linear(64->16) -> GELU -> Linear(16->64)   | |
|  +-----------------------|---------------------------------------+ |
|                          v                                         |
|  DomainReconstructionHead [64 -> 52]                  [TRAINABLE]  |
|                          |                                         |
|                          v                                         |
|  Reconstructed Window: X_hat [B, L=128, 52]                        |
+--------------------------------------------------------------------+
```

### Verified Parameter Economy (`target_dim = 52`)
- **Total Parameters:** `163,748`
- **Frozen Backbone Weights:** `150,080` (`91.65%`)
- **Trainable Adaptation Weights:** `13,668` (`8.35%`)

---

## 5. Methodological Audit & Leakage Remediation

An independent audit identified critical scientific flaws in early experimental code:

### The Historical Flaw
Early scripts fitted constant-column detection, median imputation, and `IndustrialScaler` across the entire `68,000`-row target training pool before allocating few-shot budgets, and sliced pre-windowed sequences without embargo gaps—allowing observation overlap across split boundaries.

### The Remediation (Methodological Audit & Pipeline Hardening)
1. **Raw Timeline Partitioning:** Implemented `partition_raw_timeline_budget()` and `allocate_raw_target_budget()` to slice raw un-normalized arrays first.
2. **Train-Only Fitting:** Constant filtering, median imputation, and scaling fit exclusively on the budgeted `train` slice.
3. **Physical Embargo Gaps:** Discards buffers $\ge 128$ timesteps between `train`, `val`, and `cal` slices to prevent window overlap.
4. **Quarantine of Legacy Results:** All pre-audit outputs were isolated in `results/transfer_experiments/wadi_to_swat/legacy_unverified/` and excluded from scientific claims.

---

## 6. Current Verification Status & Open Challenges

- **Automated Test Suite:** `.venv\Scripts\pytest.exe -ra` — **60 passed, 0 failed** (38.98s across 10 test modules).
- **Pretrained Source Checkpoint:** WADI pretraining ran 6 epochs (`hybrid` 20% masking), reaching `0.1894` masked validation MSE (`results/pretraining/wadi/best_pretrain_model.pt`).
- **Key Open Issues:**
  - **Issue A (Zero-Shot Export):** `pretrained_backbone.pt` saves encoder/positional weights without projections or threshold metadata; heterogeneous zero-shot (`92 -> 52`) remains undefined without explicit sensor mapping.
  - **Issue B (1% Calibration Variance):** At 1% SWaT (`680` rows), after `386` train rows and a `128`-row embargo, `cal` receives `166` rows = **2 sliding windows**, creating threshold estimation variance.
  - **Issue C (No-Validation Checkpointing):** When `val_loader is None`, `ModelTrainer.fit()` currently selects checkpoints by lowest `train_loss` instead of terminal epoch weights.
  - **Issue H (Benchmark Execution):** Full multi-seed runs of `experiments/run_transfer_experiments.py` await execution on dedicated compute.

---

## 7. Benchmark Matrix & Six-Phase Roadmap

- **Experimental Matrix:** `0%` zero-shot + 4 models (`LSTM Autoencoder`, `Scratch Transformer`, `Pretrained Adapter`, `Pretrained Full Fine-Tune`) across `1%`, `5%`, `10%`, and `100%` budgets (`17` conditions per seed).
- **Roadmap Timeline:**
  - **Phase 1 (Immediate):** Protocol & checkpoint stabilization (fix Issue C, extend `export_backbone()`, align seeds).
  - **Phase 2 (Q4 2026):** Execute multi-seed real-data benchmark across `SWaT A8`.
  - **Phase 3 (Q4 2026):** **Statistical Analysis** — compute empirical means, standard deviations, bootstrap CIs, and Wilcoxon tests.
  - **Phase 4 (Q1 2027):** Modality-grouped sensor adapters and physics-informed constraints.
  - **Phase 5 (Q2 2027):** Reverse cross-facility transfer (`SWaT -> WADI`) on physical historian telemetry.
  - **Phase 6 (Q2 2027):** Final academic reporting and reproducible benchmark release.
