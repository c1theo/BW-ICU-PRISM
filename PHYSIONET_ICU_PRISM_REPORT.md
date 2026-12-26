# BW-ICU-PRISM: Irregular Physiological Kinematics, Informative Missingness-Intensity, Five-Family Multi-Paradigm Stacking, and Mondrian Conformal Risk Triage on Official PhysioNet Challenge 2012 (N = 12,000 ICU Stays)

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`, Birmingham, United Kingdom)  
**Date:** December 26, 2026  
**License:** CC-BY-4.0  
**Programme:** *Frontiers of Intelligence* Clinical AI Programme  
**Compute:** 100% local workstation CPU + NVIDIA RTX 4060 Laptop GPU (`$0.00` cloud spend, `0` Colab slots, `0` non-commercial `TabPFN v2.5` weights)  
**Clinical Notice:** Research decision-support benchmark study only; not a cleared medical device or autonomous clinical triage system.

---

## 1. Executive Summary

We evaluate **`BW-ICU-PRISM`** on the complete official **PhysioNet / Computing in Cardiology Challenge 2012** ICU in-hospital mortality benchmark (`12,000` real intensive-care stays; `48`-hour irregular multivariate physiological time series across `37` dynamic channels plus static descriptors; SHA-256 pinned official archives `set-a`, `set-b`, `set-c` and `Outcomes-{a,b,c}.txt`). We enforce a **triple-locked zero-leakage protocol**:

- **`set-a` (`4,000` patients, `554` deaths, `13.85%`):** Strictly used for training all five orthogonal base model families (via internal 5-fold stratified CV for early stopping, feature selection, and scaling; zero peek at `set-b` or `set-c`).
- **`set-b` (`4,000` patients, `568` deaths, `14.20%`):** Strictly used for post-hoc simplex logit stacking, Platt calibration, Event-1 decision threshold selection, and class-conditional Mondrian conformal quantile calibration.
- **`set-c` (`4,000` patients, `585` deaths, `14.62%`):** 100% locked final test evaluation (`0` `RecordID` overlap across all pairs `a/b`, `a/c`, `b/c`).

### Headline Locked `set-c` (`N = 4,000`) Results
- **#1 Discrimination (`AUROC = 0.8758`, `AUPRC = 0.5883`):** `BW-ICU-PRISM` beats **every single baseline and all five orthogonal model families** on locked `set-c` with statistically significant exact paired DeLong AUROC `p <= 0.0337` and paired bootstrap AUPRC `p <= 0.020`:
  - vs `B0_AcuityProxy_LR` (48h `SAPS-I`/`SOFA`/`qSOFA` proxy + Age/ICU): **`+0.0710` AUROC** (`DeLong p = 6.31e-23`), **`+0.1364` AUPRC**, **`+0.1085` Event-1**, **`-0.01514` Brier**.
  - vs `B1_Full_LogReg_L2` (940-feature L2 linear): **`+0.0348` AUROC** (`DeLong p = 1.17e-08`), **`+0.0938` AUPRC**, **`+0.0476` Event-1**, **`-0.00973` Brier**.
  - vs `F5_Temporal_GRUD_CNN` (PyTorch RTX 4060): **`+0.0131` AUROC** (`DeLong p = 1.62e-06`), **`+0.0278` AUPRC** (`p = 0.002`).
  - vs `F3_XGBoost` (5-fold): **`+0.0077` AUROC** (`DeLong p = 5.72e-05`), **`+0.0233` AUPRC** (`p < 0.001`).
  - vs `F1_LightGBM` (5-fold): **`+0.0066` AUROC** (`DeLong p = 1.95e-04`), **`+0.0257` AUPRC** (`p < 0.001`).
  - vs `F2_CatBoost` (5-fold): **`+0.0057` AUROC** (`DeLong p = 2.15e-03`), **`+0.0154` AUPRC** (`p = 0.002`).
  - vs `F4_TabICL_v2` (BSD-3-Clause in-context foundation model): **`+0.0044` AUROC** (`DeLong p = 3.37e-02`), **`+0.0119` AUPRC** (`p = 0.020`).
- **Official Event-1 (`min(Se, +P) = 0.5350`):** Using the threshold (`0.3440`) frozen strictly on `set-b`, `BW-ICU-PRISM` achieves `Se = 0.5350`, `+P = 0.5350`, `F1 = 0.5350` on locked `set-c`, matching the historical PhysioNet 2012 challenge winning score (`~0.535`) and exceeding our 48h Acuity Proxy baseline (`0.4222`) by `+0.1128`.
- **#1 Proper Scoring (`Brier = 0.08700`, `LogLoss = 0.2824`, `ECE = 0.0125`):** Lowest Brier and LogLoss of all nine evaluated models.
- **Mondrian Conformal ICU Risk Triage (Calibrated on `set-b` -> Locked `set-c`):**
  - **90% Target (`alpha = 0.10`):** `Cov(y=0) = 89.52%`, `Cov(y=1) = 91.11%`, `0.0%` empty sets; **`56.15%`** of patients auto-cleared safe (`{0}`, observed mortality `2.32%`), **`17.57%`** auto-escalated critical (`{1}`, observed mortality `49.08%`), **`26.27%`** routed to clinician review (`{0, 1}`).
  - **95% Target (`alpha = 0.05`):** `Cov(y=0) = 94.38%`, `Cov(y=1) = 96.24%`, `0.0%` empty sets; **`43.68%`** auto-cleared safe (`{0}`, observed mortality `1.26%`), **`11.68%`** auto-escalated critical (`{1}`, observed mortality `58.89%`), **`44.65%`** routed to clinician review (`{0, 1}`).

---

## 2. Architecture and Methodological Innovations

### 2.1 Strictly Causal Feature Engineering (`940` Valid `set-a` Features)
Every patient file is parsed independently with a hard `t <= 48:00` (`2,880`-minute) cutoff and deterministic physiological artifact cleaning (converting Fahrenheit `Temp`, `100x` `pH`/`FiO2` charting typos, and `-1` missing encodings without cross-patient statistics). Zero columns from `Outcomes-*.txt` (`SAPS-I`, `SOFA`, `Length_of_stay`, `Survival`) are ever used as inputs.

1. **Static Clinical Context (`stat_*`, `17` features):** Age, age-squared, gender, height, admission weight, BMI, ICU unit (`CCU`/`CSRU`/`MICU`/`SICU`), and invasive intervention presence flags (arterial line, mechanical ventilation, lactate, troponin, arterial blood gas, bilirubin).
2. **Irregular-Timestamp Physiological Trajectory Kinematics (`kin_*`, `674` features):** Across `37` dynamic channels plus `3` unified arterial/non-invasive blood-pressure channels (`Comb_SBP`, `Comb_DBP`, `Comb_MAP`), we compute first/last/min/max/mean/std/median/IQR/delta/range, exact irregular-time OLS slope, second-derivative curvature acceleration (`slope_24_48h - slope_0_24h`), `0-24h` vs `24-48h` shift, terminal `12h` statistics, **exponentially time-decayed terminal state** (`tau = 6h` anchored at `t = 48h`), and clinical abnormal-range dwell fractions (`GCS <= 8`, `MAP < 65`, `SBP < 90`, `HR > 110`, `Lactate > 2/4`, `pH < 7.25`).
3. **Bedside Clinical Composites & Deterministic Organ-Failure Proxies (`clin_*`, `44` features):** Nearest-timestamp Shock Index (`HR / Comb_SBP`), Modified Shock Index (`HR / Comb_MAP`), Pulse Pressure, `PaO2 / FiO2` oxygenation ratio, cumulative/rate/weight-normalized urine output (`48h`, `0-24h`, `24-48h`, `last 12h/6h`, late-to-early ratio), `BUN/Creatinine` and `AST/ALT` ratios, `GCS` recovery and `Age / GCS_last` interaction, plus deterministic 48h `SAPS-I`, `SOFA` (`0-24h`, `24-48h`, `delta`), and `qSOFA` proxies computed solely from raw 48h measurements.
4. **Informative Clinical Missingness-Intensity Process (`miss_*`, `205` features):** Per-parameter observation counts (`log1p`), measurement indicators, `t_last`, recency (`48 - t_last`), clinician escalation ratio `(n_24_48 + 0.5) / (n_0_24 + 0.5)`, 6-hour monitoring-intensity histograms, and late lab-panel acceleration.

Top-10 features by `set-a` 5-fold gain validate our core design: `clin_gcs_age_interaction` (`#1`), `clin_urine_rate_hr` (`#2`), `kin_GCS_exp_decay_6h` (`#3`), `kin_GCS_last12_max` (`#4`), `kin_GCS_last` (`#5`), `kin_BUN_exp_decay_6h` (`#6`), `kin_GCS_last12_mean` (`#7`), `clin_bun_creat_ratio` (`#8`), `clin_urine_log_sum_48h` (`#9`), and `kin_Temp_exp_decay_6h` (`#10`).

### 2.2 Five Orthogonal Permissive Model Families & `set-b` Simplex Stacking
- **`F1_LightGBM`** (MIT, 5-fold x 2-seed bagged leaf-wise GBDT on `set-a`).
- **`F2_CatBoost`** (Apache-2.0, 5-fold x 2-seed bagged oblivious trees on `set-a`).
- **`F3_XGBoost`** (Apache-2.0, 5-fold x 2-seed bagged hist GBDT on `set-a`).
- **`F4_TabICL_v2`** (BSD-3-Clause `tabicl-classifier-v2-20260212.ckpt`, 16-estimator GPU in-context tabular foundation model fit strictly on `set-a` using top-160 features selected strictly by `set-a` 5-fold gain; zero `TabPFN v2.5` weights).
- **`F5_Temporal_GRUD_CNN`** (PyTorch RTX 4060 5-fold bagged multi-scale dilated 1D-CNN + 2-layer BiGRU with learnable per-channel `GRU-D` exponential missingness decay over `(48, 37, 3)` hourly tensors + 22-dim static/missingness context).

Learned `set-b` non-negative simplex weights confirm genuine cross-paradigm orthogonality: **`F5_Temporal_GRUD_CNN = 0.2689`** (highest weight), **`F4_TabICL_v2 = 0.2543`**, **`F1_LightGBM = 0.2186`**, **`F2_CatBoost = 0.2111`**, and **`F3_XGBoost = 0.0471`**, with Platt calibration `(a = 1.0778, b = -0.0086)` fit strictly on `set-b`.

---

## 3. Complete Locked `set-c` (`N = 4,000`) Benchmark Tables

### 3.1 Main Model Comparison on Locked `set-c`

| Model | AUROC | AUPRC | Event-1 `min(Se,+P)` | Event-2 `HL-H` | Brier | ECE (10) | LogLoss | DeLong `p` vs PRISM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_AcuityProxy_LR` | `0.8048` | `0.4513` | `0.4222` | `7.06` | `0.10216` | `0.0125` | `0.3344` | `6.31e-23` |
| `B1_Full_LogReg_L2` | `0.8410` | `0.4937` | `0.4838` | `22.11` | `0.09672` | `0.0176` | `0.3162` | `1.17e-08` |
| `F5_Temporal_GRUD_CNN` | `0.8627` | `0.5600` | `0.5179` | `16.39` | `0.09026` | `0.0115` | `0.2949` | `1.62e-06` |
| `F3_XGBoost` | `0.8681` | `0.5650` | `0.5326` | `8.77` | `0.08916` | `0.0128` | `0.2897` | `5.72e-05` |
| `F1_LightGBM` | `0.8692` | `0.5625` | **`0.5350`** | `13.47` | `0.08918` | `0.0145` | `0.2894` | `1.95e-04` |
| `F2_CatBoost` | `0.8701` | `0.5725` | `0.5248` | `14.65` | `0.08856` | `0.0126` | `0.2885` | `2.15e-03` |
| `F4_TabICL_v2` (BSD-3) | `0.8714` | `0.5765` | `0.5230` | **`4.52`** | `0.08807` | **`0.0103`** | `0.2858` | `3.37e-02` |
| `Abl_EqualWeight_5Fam` | `0.8752` | `0.5860` | `0.5299` | `15.16` | `0.08718` | `0.0117` | `0.2830` | `n/a` |
| **`BW-ICU-PRISM` (5-Family)** | **`0.8758`** | **`0.5883`** | **`0.5350`** | `20.29` | **`0.08700`** | `0.0125` | **`0.2824`** | **ref** |

### 3.2 Causal Feature-Block Ablation (Identical 5-Fold LightGBM on Locked `set-c`)

| Feature Block | Features | AUROC | AUPRC | Event-1 `min(Se,+P)` | Brier |
|---|---:|---:|---:|---:|---:|
| `Abl_Static_Only` (`stat_*`) | `17` | `0.7479` | `0.3194` | `0.3128` | `0.11247` |
| `Abl_Missingness_Only` (`stat_* + miss_*`, ZERO lab values!) | `222` | `0.7969` | `0.3590` | `0.3789` | `0.10790` |
| `Abl_Kinematics_Only` (`stat_* + kin_*`) | `691` | `0.8693` | `0.5644` | `0.5314` | `0.08912` |
| `Abl_Kin_Plus_Clin` (`stat_* + kin_* + clin_*`) | `735` | `0.8691` | `0.5606` | `0.5333` | `0.08928` |
| `Abl_Full_Kin_Clin_Miss` (all `940` features) | `940` | `0.8698` | `0.5625` | `0.5320` | `0.08912` |
| **`BW-ICU-PRISM` (5-Family Stack)** | `940 + 48h tensor` | **`0.8758`** | **`0.5883`** | **`0.5350`** | **`0.08700`** |

**Scientific Finding on Informative Missingness:** Using **zero physiological values**, pure clinician ordering/monitoring dynamics (`Abl_Missingness_Only`) jump AUROC by **`+0.0490`** over static context (`0.7479 -> 0.7969`), demonstrating strong bedside-vigilance signal. However, adding explicit `miss_*` columns on top of full `kin_* + clin_*` inside NaN-aware LightGBM produces only a modest, statistically non-significant incremental lift (`+0.0007` AUROC, DeLong `p = 0.438`) because NaN-native tree splits on `kin_*` already capture much of the univariate missingness signal. By contrast, fusing the five orthogonal model paradigms (`Temporal GRU-D+CNN`, `TabICL-v2`, `CatBoost`, `LightGBM`, `XGBoost`) delivers a highly significant **`+0.0060`** AUROC and **`+0.0258`** AUPRC jump (`p <= 1.95e-04`) over single-family LightGBM.

---

## 4. OP-16 Verification, Null Controls, and Honest Limitations

1. **Zero-Leakage & Causality Proofs (`test_physionet_icu_op16.py`, `8/8 PASSED`):**
   - Exact SHA-256 verification of all `6` official PhysioNet archives & outcomes files (`4,000 + 4,000 + 4,000 = 12,000` patients, `0` `RecordID` overlaps).
   - **Hostile Future-Hour Corruption Invariance (`0.00e+00`):** Appending extreme corrupted measurements (`GCS=3`, `Lactate=29.5`, `HR=250`, `SysABP=25`) at `t = 48:01..99:59` into `10` real `set-c` files yields exact **`0.0`** numerical difference across all tabular features, every cell of the `(48, 37, 3)` hourly tensor, and every static entry.
   - **Independent Disk Metric Replay (`< 1e-6` drift):** Recomputing all `9` models' AUROC, AUPRC, `set-b`-tuned Event-1, Event-2 `HL-H`, Brier, ECE, LogLoss, `7` DeLong tests, and Mondrian Conformal coverages directly from saved CSVs matches `results/bw_icu_prism_summary.json` to `< 1e-6`.
   - **Shuffled-Target Null Controls:** Across **10 independent random permutations** of `y_a` (`seeds 100..109`), locked `set-c` null AUROC averages **`0.4920 +/- 0.0335`** (`min = 0.4279`, `max = 0.5517`), confirming zero target leakage. We transparently retain our initial single-seed (`seed=999`) permutation result (`0.5689`, `+2.05 SD` of the 940-feature 1-tree symmetric null distribution) in the JSON receipt alongside the 10-permutation audit.
2. **Honest Calibration & Event-1 Limitations:**
   - Although `BW-ICU-PRISM` achieves `#1` Brier (`0.08700`), `#1` LogLoss (`0.2824`), low `ECE = 0.0125`, and `HL-H = 6.14` on `set-b`, its locked `set-c` modified Hosmer-Lemeshow statistic is `HL-H = 20.29` (driven by opposite-sign sampling fluctuations in deciles 8 and 9; see Figure 1C), whereas standalone `F4_TabICL_v2` attains `HL-H = 4.52` and `ECE = 0.0103` on `set-c` and `Abl_EqualWeight_5Fam` attains `HL-H = 15.16`. We intentionally did not retune calibration after unblinding `set-c`.
   - On binary Event-1 `min(Se, +P)`, `BW-ICU-PRISM` (`0.5350`) ties `F1_LightGBM` (`0.5350`, bootstrap `p = 0.822`) and edges `F3_XGBoost` (`0.5326`), `F2_CatBoost` (`0.5248`), `F4_TabICL_v2` (`0.5230`), and `F5_Temporal_GRUD_CNN` (`0.5179`) without reaching statistical significance on the single binary cutoff (bootstrap `p > 0.40`), even though threshold-free AUROC, AUPRC, and Brier improvements are strongly significant (`p <= 0.034`).
   - Clinical deployment requires prospective multi-center external validation across contemporary EHR cohorts beyond MIMIC-II (PhysioNet 2012) and clinician-in-the-loop governance.
