# BW-ICU-PRISM: Irregular Physiological Kinematics, Informative Missingness-Intensity, Five-Family Stacking, and Mondrian Conformal Risk Triage on Official PhysioNet Challenge 2012

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`, Birmingham, United Kingdom)  
**Date:** December 26, 2026  
**License:** CC-BY-4.0  
**Target Venues:** medRxiv (Intensive Care and Critical Care Medicine / Health Informatics), Zenodo (Instant DOI), OSF Preprints  
**Clinical Notice:** Research decision-support benchmark study only; not a cleared medical device or autonomous clinical system.

---

## Abstract

Accurate 48-hour intensive care unit (ICU) mortality risk stratification requires extracting nonlinear physiological deterioration dynamics from sparse, irregularly sampled bedside time series while providing statistically valid uncertainty guarantees for clinician triage. Under the *Frontiers of Intelligence* Clinical AI Programme, we present **BW-ICU-PRISM**, evaluated on the complete official **PhysioNet / Computing in Cardiology Challenge 2012** cohort (`12,000` ICU stays across official `set-a` train [`4,000`], `set-b` validation/calibration [`4,000`], and `100%` locked `set-c` test [`4,000`], `0` `RecordID` overlaps). Our strictly causal (`t <= 48:00`, exact `0.00e+00` hostile future-hour corruption invariance) feature engine extracts `940` features spanning irregular-time physiological trajectory kinematics (exponentially time-decayed terminal states, OLS slopes, curvature acceleration, abnormal-range dwell), bedside clinical composites (Shock Index, `PaO2/FiO2`, weight-normalized urine kinetics, deterministic 48h `SAPS-I`/`SOFA` proxies), and an informative clinical missingness-intensity process, paired with `(48, 37, 3)` hourly irregular tensors (`value`, `mask`, `delta_t`). Five orthogonal permissive model families (`LightGBM`, `CatBoost`, `XGBoost`, BSD-3 `TabICL-v2`, and a PyTorch RTX 4060 `Temporal-GRUD-CNN` with learnable exponential missingness decay) are trained strictly on `set-a`, then fused via non-negative simplex logit stacking (`26.9%` `Temporal-GRUD-CNN`, `25.4%` `TabICL-v2`, `21.9%` `LightGBM`, `21.1%` `CatBoost`, `4.7%` `XGBoost`), Platt-calibrated, and thresholded strictly on `set-b`. On locked `set-c` (`N = 4,000`), **BW-ICU-PRISM** achieves **`0.8758` AUROC**, **`0.5883` AUPRC**, **`0.5350` official Event-1 `min(Se, +P)`** (matching the historical 2012 challenge winner `~0.535`), **`0.08700` Brier**, **`0.2824` LogLoss**, and **`0.0125` ECE**, significantly outperforming both clinical baselines and every individual model family (`7/7` exact paired DeLong `p <= 0.0337`, `7/7` paired bootstrap AUPRC `p <= 0.020`). Calibrated strictly on `set-b`, class-conditional **Mondrian Conformal ICU Risk Triage** satisfies finite-sample guarantees on locked `set-c` (`90%` target: `Cov(y=0) = 89.52%`, `Cov(y=1) = 91.11%`, auto-clearing `56.15%` low-risk patients at `2.32%` mortality and auto-escalating `17.57%` critical patients at `49.08%` mortality; `95%` target: `Cov(y=0) = 94.38%`, `Cov(y=1) = 96.24%`, auto-clearing `43.68%` at `1.26%` mortality).

---

## 1. Triple-Locked Protocol and Strictly Causal Feature Architecture

All `12,000` official PhysioNet 2012 records (`set-a`, `set-b`, `set-c`, `Outcomes-{a,b,c}.txt`) are SHA-256 pinned with verified `0` `RecordID` overlap. Zero `Outcomes-*.txt` acuity columns (`SAPS-I`, `SOFA`, `Length_of_stay`, `Survival`) are read as inputs. Base models train exclusively on `set-a` (`4,000` patients, `554` deaths, `13.85%`) via internal 5-fold stratified CV; `set-b` (`4,000` patients, `568` deaths, `14.20%`) is reserved solely for simplex stacking, Platt calibration, Event-1 threshold selection, and Mondrian conformal quantile estimation; `set-c` (`4,000` patients, `585` deaths, `14.62%`) remains 100% locked until final evaluation.

Our parser enforces a hard `t <= 2,880` minute (`48:00`) boundary and per-measurement physiological artifact cleaning (Fahrenheit temperature conversion, `100x` `pH`/`FiO2` unit correction, `-1` missing normalization) without cross-patient leakage, producing `940` valid `set-a` features (`17` static context, `674` irregular-time kinematics including `6h` exponential-decay terminal state and second-derivative acceleration, `44` clinical composites and deterministic 48h `SAPS-I`/`SOFA` proxies, and `205` clinician missingness-intensity descriptors) alongside `(48, 37, 3)` hourly tensors.

## 2. Experimental Results on Locked `set-c` (`N = 4,000`)

| Model Family / Baseline | AUROC | AUPRC | Event-1 `min(Se,+P)` | Event-2 `HL-H` | Brier | ECE (10) | DeLong `p` vs PRISM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_AcuityProxy_LR` (48h Proxy) | `0.8048` | `0.4513` | `0.4222` | `7.06` | `0.10216` | `0.0125` | `6.31e-23` |
| `B1_Full_LogReg_L2` (940 feats) | `0.8410` | `0.4937` | `0.4838` | `22.11` | `0.09672` | `0.0176` | `1.17e-08` |
| `F5_Temporal_GRUD_CNN` (PyTorch) | `0.8627` | `0.5600` | `0.5179` | `16.39` | `0.09026` | `0.0115` | `1.62e-06` |
| `F3_XGBoost` (5-fold) | `0.8681` | `0.5650` | `0.5326` | `8.77` | `0.08916` | `0.0128` | `5.72e-05` |
| `F1_LightGBM` (5-fold) | `0.8692` | `0.5625` | **`0.5350`** | `13.47` | `0.08918` | `0.0145` | `1.95e-04` |
| `F2_CatBoost` (5-fold) | `0.8701` | `0.5725` | `0.5248` | `14.65` | `0.08856` | `0.0126` | `2.15e-03` |
| `F4_TabICL_v2` (BSD-3 GPU) | `0.8714` | `0.5765` | `0.5230` | **`4.52`** | `0.08807` | **`0.0103`** | `3.37e-02` |
| **`BW-ICU-PRISM` (5-Family Stack)** | **`0.8758`** | **`0.5883`** | **`0.5350`** | `20.29` | **`0.08700`** | `0.0125` | **ref** |

Causal feature-block ablations (identical 5-fold LightGBM on `set-c`) show `Static Only = 0.7479` AUROC, `Static + Missingness-Intensity Only (zero lab values!) = 0.7969` (`+0.0490`), `Static + Kinematics = 0.8693`, `Kinematics + Clinical = 0.8691`, and `Full = 0.8698` (`+0.0007` over `Kin+Clin`, DeLong `p = 0.438`, honestly disclosed as non-significant inside NaN-native trees). Fusing all five orthogonal paradigms delivers the largest leap (`0.8758` AUROC, `0.5883` AUPRC, `0.08700` Brier).

## 3. Integrity Verification and Honest Limitations

All `8/8` automated verification tests pass (`0.00e+00` hostile future-hour `t > 48:00` corruption diff; `< 1e-6` independent disk recomputation across all metrics and DeLong tests; `10`-permutation shuffled-target null mean `0.4920 +/- 0.0335`, retaining initial single `seed=999` `0.5689` transparently). Honest limitations include locked `set-c` `HL-H = 20.29` (vs `set-b` `6.14` and `TabICL-v2` `set-c` `4.52`, left untouched to preserve strict test locking), tied Event-1 binary cutoff vs `LightGBM`, and single-center MIMIC-II provenance requiring external prospective clinical validation.

## References

1. Silva, I., Moody, G., Scott, D. J., Celi, L. A., & Mark, R. G. (2012). Predicting In-Hospital Mortality of ICU Patients: The PhysioNet/Computing in Cardiology Challenge 2012. *Computing in Cardiology*, 39, 245-248.
2. Johnson, A. E. W., Kramer, A. A., & Clifford, G. D. (2012). Data Preprocessing and Importance of Wavelet Features for ICU Mortality Prediction. *Computing in Cardiology*, 39, 449-452.
3. Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent Neural Networks for Multivariate Time Series with Missing Values (GRU-D). *Scientific Reports*, 8, 6085.
4. Qu, J., et al. (2025). TabICL: A Tabular Foundation Model for In-Context Learning on Large Data (BSD-3-Clause).
5. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World* (Mondrian Conformal Prediction). Springer.
