# BW-ICU-PRISM: Irregular Physiological Kinematics, Informative Missingness-Intensity, Five-Family Stacking, and Mondrian Conformal Risk Triage on Official PhysioNet Challenge 2012

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai), Birmingham, United Kingdom)  
**Programme:** *Frontiers of Intelligence* Clinical AI Programme  
**License:** MIT (Code) / CC-BY-4.0 (Preprint and Verification Reports)  
**Clinical Notice:** Research decision-support benchmark study only; not a cleared medical device or autonomous clinical triage system.

---

## Headline Verified Results on 100% Locked `set-c` (`N = 4,000` ICU Stays)

Evaluated under a strict **triple-locked zero-leakage protocol** on all `12,000` official PhysioNet / Computing in Cardiology Challenge 2012 ICU stays (`set-a` 4,000 strict train via 5-fold internal CV; `set-b` 4,000 strict validation/calibration/conformal set; `set-c` 4,000 locked test set; `0` `RecordID` overlaps; exact `0.00e+00` hostile future-hour `t > 48:00` corruption invariance; `0` `TabPFN v2.5` weights):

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

- **Mondrian Conformal ICU Risk Triage (`set-b` -> locked `set-c`, `0.0%` empty sets):**
  - `90%` Target (`alpha = 0.10`): `Cov(y=0) = 89.52%`, `Cov(y=1) = 91.11%`; auto-clears `56.15%` low-risk stays (`2.32%` mortality), auto-escalates `17.57%` critical stays (`49.08%` mortality), routes `26.27%` to clinician review.
  - `95%` Target (`alpha = 0.05`): `Cov(y=0) = 94.38%`, `Cov(y=1) = 96.24%`; auto-clears `43.68%` low-risk stays (`1.26%` mortality), auto-escalates `11.68%` critical stays (`58.89%` mortality), routes `44.65%` to clinician review.

![BW-ICU-PRISM Locked set-c Clinical Dashboard](results/fig1_bw_icu_prism_dashboard.png)

## Reproducibility and Verification

1. Download official PhysioNet Challenge 2012 files (`set-{a,b,c}.tar.gz` and `Outcomes-{a,b,c}.txt`) from `https://physionet.org/content/challenge-2012/1.0.0/` into `data/` and verify against `data/manifest_physionet2012_sha256.json`.
2. Run `python run_icu_prism.py` to reproduce feature extraction, 5-family training, `set-b` stacking/calibration, and locked `set-c` evaluation.
3. Run `python -m pytest -v test_physionet_icu_op16.py` (`8/8 PASSED`: SHA-256 & zero overlap, `0.00e+00` hostile future-hour `t > 48:00` corruption invariance, `< 1e-6` independent CSV metric replay across all 9 models & 7 DeLong tests, 10-permutation shuffled-target null `0.4920 +/- 0.0335`, Mondrian conformal coverage).

## Repository Contents

- `icu_features.py`: Strictly causal `t <= 48:00` physiological kinematics, clinical composites, missingness-intensity, and `(48, 37, 3)` hourly tensor extractor.
- `icu_temporal_net.py`: PyTorch Multi-Scale Dilated 1D-CNN + Learnable-Decay `GRU-D` BiGRU network.
- `icu_metrics.py`: Official Event-1 `min(Se, +P)`, Event-2 Hosmer-Lemeshow `H`, ECE, exact DeLong paired test, paired bootstrap, and Mondrian conformal triage.
- `run_icu_prism.py`, `make_dashboard.py`, `test_physionet_icu_op16.py`: End-to-end training, 300-DPI dashboard rendering, and automated `OP-16` audit suite.
- `results/`: Full JSON receipt (`bw_icu_prism_summary.json`), locked `set-c` & `set-b` prediction CSVs, and 300-DPI dashboard PNG.
- `paper/`: Camera-ready CC-BY-4.0 preprint (`PREPRINT.{md,tex,pdf}`, `zenodo_metadata.json`, `VENUE_AND_REPRODUCIBILITY_CHECKLIST.md`).
- `PHYSIONET_ICU_PRISM_REPORT.md`: Complete technical report with ablations and honest disclosures.
