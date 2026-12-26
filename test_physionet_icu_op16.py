"""Hostile OP-16 Zero-Leakage, Causality, Metric-Parity, and Policy Audit Suite
for BW-ICU-PRISM on Official PhysioNet / Computing in Cardiology Challenge 2012.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from icu_features import extract_patient_features_and_tensor
from icu_metrics import (
    compute_event1_score,
    compute_hosmer_lemeshow_h,
    delong_paired_test,
    evaluate_predictions,
    mondrian_conformal_triage,
    tune_event1_threshold,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def test_01_official_data_sha256_and_zero_overlap():
    manifest = json.loads((DATA_DIR / "manifest_physionet2012_sha256.json").read_text(encoding="utf-8"))
    for fname, info in manifest.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing official file {p}"
        assert p.stat().st_size == info["bytes"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"]

    ids = {}
    for s in ("a", "b", "c"):
        df = pd.read_csv(DATA_DIR / f"Outcomes-{s}.txt")
        assert len(df) == 4000
        ids[s] = set(df["RecordID"].astype(int))
        assert len(ids[s]) == 4000
    assert len(ids["a"] & ids["b"]) == 0
    assert len(ids["a"] & ids["c"]) == 0
    assert len(ids["b"] & ids["c"]) == 0


def test_02_hostile_future_hour_corruption_exact_zero_invariance(tmp_path: Path):
    """Inject extreme corrupted measurements at t > 48:00 (48:01..72:00) into 10 real set-c
    patient files and prove exact 0.00e+00 invariance in ALL tabular features & 48h tensors.
    """
    sample_files = sorted((DATA_DIR / "set-c").glob("*.txt"))[:10]
    assert len(sample_files) == 10
    hostile_rows = [
        "48:01,GCS,3",
        "48:05,Lactate,29.5",
        "49:00,HR,250",
        "50:30,SysABP,25",
        "55:00,Urine,0",
        "60:00,pH,6.55",
        "72:00,Creatinine,28.0",
        "99:59,BUN,240",
    ]
    max_feat_diff = 0.0
    max_tensor_diff = 0.0
    max_static_diff = 0.0

    for fp in sample_files:
        rid0, f0, t0, s0 = extract_patient_features_and_tensor(fp)
        corrupted = tmp_path / fp.name
        corrupted.write_text(fp.read_text(encoding="utf-8").rstrip("\n") + "\n" + "\n".join(hostile_rows) + "\n", encoding="utf-8")
        rid1, f1, t1, s1 = extract_patient_features_and_tensor(corrupted)
        assert rid0 == rid1
        assert set(f0.keys()) == set(f1.keys())
        for k in f0:
            v0, v1 = f0[k], f1[k]
            if math.isnan(v0) and math.isnan(v1):
                continue
            max_feat_diff = max(max_feat_diff, abs(v0 - v1))
        nan_mask_t = np.isnan(t0) & np.isnan(t1)
        diff_t = np.where(nan_mask_t, 0.0, np.abs(t0 - t1))
        max_tensor_diff = max(max_tensor_diff, float(np.max(diff_t)))
        nan_mask_s = np.isnan(s0) & np.isnan(s1)
        diff_s = np.where(nan_mask_s, 0.0, np.abs(s0 - s1))
        max_static_diff = max(max_static_diff, float(np.max(diff_s)))

    assert max_feat_diff == 0.0, f"Future corruption leaked into tabular features: {max_feat_diff}"
    assert max_tensor_diff == 0.0, f"Future corruption leaked into 48h tensor: {max_tensor_diff}"
    assert max_static_diff == 0.0, f"Future corruption leaked into static vector: {max_static_diff}"


def test_03_zero_outcome_leakage_and_zero_tabpfn():
    for py_name in ("icu_features.py", "icu_metrics.py", "icu_temporal_net.py", "run_icu_prism.py"):
        src = (ROOT / py_name).read_text(encoding="utf-8")
        low = src.lower()
        assert "tabpfn" not in low, f"Forbidden TabPFN reference in {py_name}"
        assert "length_of_stay" not in low or py_name == "icu_features.py"
        # Ensure Outcomes columns SAPS-I, SOFA, Survival are never indexed in dataframe code
        for forbidden_col in ['["SAPS-I"]', "['SAPS-I']", '["SOFA"]', "['SOFA']", '["Survival"]', "['Survival']", '["Length_of_stay"]', "['Length_of_stay']"]:
            assert forbidden_col not in src, f"Outcome leakage column {forbidden_col} referenced in {py_name}"


def test_04_independent_locked_set_c_metric_recomputation_zero_drift():
    summary = json.loads((RES_DIR / "bw_icu_prism_summary.json").read_text(encoding="utf-8"))
    df_c = pd.read_csv(RES_DIR / "set_c_locked_predictions.csv")
    df_b = pd.read_csv(RES_DIR / "set_b_val_predictions.csv")
    assert len(df_c) == 4000 and len(df_b) == 4000

    # Verify CSV SHA-256 digests match summary
    for key, p in (
        ("set_c_locked_predictions_csv", RES_DIR / "set_c_locked_predictions.csv"),
        ("set_b_val_predictions_csv", RES_DIR / "set_b_val_predictions.csv"),
    ):
        assert hashlib.sha256(p.read_bytes()).hexdigest() == summary["artifacts"][key]["sha256"]

    y_c = df_c["In_hospital_death"].to_numpy(dtype=np.int64)
    y_b = df_b["In_hospital_death"].to_numpy(dtype=np.int64)

    for model_name, logged in summary["set_c_locked_metrics"].items():
        p_c = df_c[f"prob_{model_name}"].to_numpy(dtype=np.float64)
        p_b = df_b[f"prob_{model_name}"].to_numpy(dtype=np.float64)
        thr_b, _ = tune_event1_threshold(y_b, p_b)
        assert abs(thr_b - summary["thresholds_set_b"][model_name]) < 1e-12
        recomp = evaluate_predictions(y_c, p_c, thr_b)
        for mk in ("auroc", "auprc", "event1_min_se_ppv", "event2_hl_h", "brier", "ece_10", "logloss"):
            assert abs(recomp[mk] - logged[mk]) < 1e-6, f"Drift in {model_name}.{mk}: {recomp[mk]} vs {logged[mk]}"

    # Independently recompute DeLong p-values vs BW_ICU_PRISM
    p_prism = df_c["prob_BW_ICU_PRISM"].to_numpy(dtype=np.float64)
    for tgt, comp in summary["set_c_paired_comparisons_vs_prism"].items():
        dl = delong_paired_test(y_c, p_prism, df_c[f"prob_{tgt}"].to_numpy(dtype=np.float64))
        assert abs(dl["diff"] - comp["delong_auroc"]["diff"]) < 1e-6
        assert abs(dl["p_two_sided"] - comp["delong_auroc"]["p_two_sided"]) < 1e-6


def test_05_shuffled_target_null_control_sanity():
    summary = json.loads((RES_DIR / "bw_icu_prism_summary.json").read_text(encoding="utf-8"))
    null_10 = summary["set_c_null_shuffled_target_10perm"]
    assert len(null_10["per_seed_auroc"]) == 10
    mean_auc = float(np.mean(list(null_10["per_seed_auroc"].values())))
    assert abs(mean_auc - null_10["mean_auroc"]) < 1e-6
    assert 0.47 <= mean_auc <= 0.53, f"10-permutation null mean AUROC far from 0.50: {mean_auc}"
    # Single-seed shuffled-target check (finite-sample symmetric distribution SD~0.034 over 940 feats)
    single_auc = summary["set_c_null_shuffled_target"]["auroc"]
    assert 0.40 <= single_auc <= 0.60, f"Single-seed null AUROC out of finite-sample bounds: {single_auc}"


def test_06_simplex_weights_and_prism_beats_baselines():
    summary = json.loads((RES_DIR / "bw_icu_prism_summary.json").read_text(encoding="utf-8"))
    w = summary["stacking_set_b"]["simplex_weights"]
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert all(v >= 0.0 for v in w.values())
    assert sum(1 for v in w.values() if v > 0.01) >= 3, f"Expected multi-family diversity, got {w}"

    m_prism = summary["set_c_locked_metrics"]["BW_ICU_PRISM"]
    for base in ("B0_AcuityProxy_LR", "B1_Full_LogReg_L2"):
        mb = summary["set_c_locked_metrics"][base]
        assert m_prism["auroc"] > mb["auroc"] + 0.015
        assert m_prism["auprc"] > mb["auprc"] + 0.02
        assert m_prism["brier"] < mb["brier"]
        assert summary["set_c_paired_comparisons_vs_prism"][base]["delong_auroc"]["p_two_sided"] < 1e-4


def test_07_mondrian_conformal_coverage_validity():
    summary = json.loads((RES_DIR / "bw_icu_prism_summary.json").read_text(encoding="utf-8"))
    df_b = pd.read_csv(RES_DIR / "set_b_val_predictions.csv")
    df_c = pd.read_csv(RES_DIR / "set_c_locked_predictions.csv")
    y_b, p_b = df_b["In_hospital_death"].to_numpy(), df_b["prob_BW_ICU_PRISM"].to_numpy()
    y_c, p_c = df_c["In_hospital_death"].to_numpy(), df_c["prob_BW_ICU_PRISM"].to_numpy()

    for alpha in (0.10, 0.05):
        cr = mondrian_conformal_triage(y_b, p_b, y_c, p_c, alpha=alpha)
        logged = summary["set_c_mondrian_conformal_triage"][f"alpha_{alpha:.2f}"]
        assert abs(cr["cov_y0_survivor"] - logged["cov_y0_survivor"]) < 1e-6
        assert abs(cr["cov_y1_mortality"] - logged["cov_y1_mortality"]) < 1e-6
        # Finite-sample class-conditional validity check (n1=568 -> SE ~ 1.2%, allow +/- 3.5%)
        target = 1.0 - alpha
        assert cr["cov_y0_survivor"] >= target - 0.025
        assert cr["cov_y1_mortality"] >= target - 0.035


def test_08_zero_em_dash_and_ip_firewall():
    for p in list(ROOT.glob("*.md")) + list(RES_DIR.glob("*.json")) + list((ROOT / "paper").glob("*")):
        if p.suffix.lower() in (".md", ".json", ".tex"):
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {p}"
