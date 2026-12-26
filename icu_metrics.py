"""Official PhysioNet Challenge 2012 evaluation metrics, exact paired significance tests
(DeLong + paired bootstrap), post-hoc calibration, and Mondrian Conformal ICU Risk Triage.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def compute_event1_score(y_true: np.ndarray, y_pred_bin: np.ndarray) -> Dict[str, float]:
    """Official PhysioNet 2012 Event 1: Score1 = min(Sensitivity, Positive Predictive Value)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred_bin, dtype=np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    se = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * se * ppv / (se + ppv)) if (se + ppv) > 0 else 0.0
    return {
        "score1_min_se_ppv": float(min(se, ppv)),
        "sensitivity": float(se),
        "ppv": float(ppv),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def tune_event1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Select Event-1 threshold strictly on validation set (set-b) maximizing min(Se, +P)."""
    y_val = np.asarray(y_val, dtype=np.int64)
    p_val = np.asarray(p_val, dtype=np.float64)
    # Candidate thresholds at sorted unique probabilities (plus fine grid)
    qs = np.linspace(0.05, 0.95, 451)
    cands = np.unique(np.concatenate([qs, np.quantile(p_val, np.linspace(0.50, 0.99, 200))]))
    best_thr = 0.5
    best_res = {"score1_min_se_ppv": -1.0, "f1": -1.0}
    for thr in cands:
        res = compute_event1_score(y_val, (p_val >= thr).astype(np.int64))
        if (res["score1_min_se_ppv"] > best_res["score1_min_se_ppv"] + 1e-12) or (
            abs(res["score1_min_se_ppv"] - best_res["score1_min_se_ppv"]) <= 1e-12
            and res["f1"] > best_res["f1"]
        ):
            best_thr = float(thr)
            best_res = res
    return best_thr, best_res


def compute_hosmer_lemeshow_h(y_true: np.ndarray, p_prob: np.ndarray, n_deciles: int = 10) -> float:
    """Official PhysioNet 2012 Event 2: Modified Hosmer-Lemeshow H calibration statistic
    across 10 equal-sized risk deciles (lower is better; well-calibrated < 15.51 at df=8).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    order = np.argsort(p, kind="mergesort")
    y_s = y_true[order]
    p_s = p[order]
    splits_y = np.array_split(y_s, n_deciles)
    splits_p = np.array_split(p_s, n_deciles)
    h_stat = 0.0
    for yg, pg in zip(splits_y, splits_p):
        ng = float(len(yg))
        if ng <= 0:
            continue
        obs = float(yg.sum())
        exp = float(pg.sum())
        p_bar = float(np.clip(exp / ng, 1e-6, 1.0 - 1e-6))
        denom = ng * p_bar * (1.0 - p_bar)
        h_stat += ((obs - exp) ** 2) / max(denom, 1e-9)
    return float(h_stat)


def compute_ece(y_true: np.ndarray, p_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width [0, 1] probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            mask = (p >= edges[b]) & (p < edges[b + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    p_prob: np.ndarray,
    event1_threshold: float,
) -> Dict[str, float]:
    p = np.clip(np.asarray(p_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=np.int64)
    e1 = compute_event1_score(y, (p >= event1_threshold).astype(np.int64))
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "event1_min_se_ppv": e1["score1_min_se_ppv"],
        "event1_sensitivity": e1["sensitivity"],
        "event1_ppv": e1["ppv"],
        "event1_f1": e1["f1"],
        "event1_threshold": float(event1_threshold),
        "event2_hl_h": compute_hosmer_lemeshow_h(y, p, n_deciles=10),
        "brier": float(brier_score_loss(y, p)),
        "ece_10": compute_ece(y, p, n_bins=10),
        "logloss": float(log_loss(y, p)),
    }


def fit_platt_temperature(y_val: np.ndarray, p_val: np.ndarray) -> Tuple[float, float]:
    """Fit post-hoc Platt / temperature scaling (a * logit(p) + b) strictly on validation set."""
    p = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    z = logit(p)
    y = np.asarray(y_val, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = params
        q = np.clip(expit(a * z + b), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res = minimize(nll, x0=np.array([1.0, 0.0]), bounds=[(0.1, 5.0), (-3.0, 3.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def apply_platt_temperature(p_prob: np.ndarray, a: float, b: float) -> np.ndarray:
    p = np.clip(np.asarray(p_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.clip(expit(a * logit(p) + b), 1e-6, 1.0 - 1e-6)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def delong_paired_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> Dict[str, float]:
    """Fast exact DeLong (1988) / Sun & Xu (2014) paired test for difference in AUROC (A - B)."""
    y = np.asarray(y_true, dtype=np.int64)
    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())
    preds = np.vstack([np.asarray(p_a, dtype=np.float64), np.asarray(p_b, dtype=np.float64)])
    aucs = np.zeros(2, dtype=np.float64)
    v10 = np.zeros((2, m), dtype=np.float64)
    v01 = np.zeros((2, n), dtype=np.float64)
    for k in range(2):
        xp = preds[k, pos]
        xn = preds[k, neg]
        tx = _compute_midrank(xp)
        ty = _compute_midrank(xn)
        tz = _compute_midrank(np.concatenate([xp, xn]))
        v10[k] = (tz[:m] - tx) / n
        v01[k] = 1.0 - (tz[m:] - ty) / m
        aucs[k] = float(v10[k].mean())
    s10 = np.cov(v10, ddof=1)
    s01 = np.cov(v01, ddof=1)
    cov = s10 / m + s01 / n
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = math.sqrt(max(var, 1e-18))
    z = diff / se
    p_two = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "se": se,
        "z": float(z),
        "p_two_sided": p_two,
    }


def paired_bootstrap_compare(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    thr_a: float,
    thr_b: float,
    n_boot: int = 1000,
    seed: int = 20261226,
) -> Dict[str, Dict[str, float]]:
    """Stratified paired bootstrap comparing model A vs model B on locked test set."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(p_a, dtype=np.float64)
    pb = np.asarray(p_b, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    d_auc, d_auprc, d_e1, d_brier = [], [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=n_pos, replace=True),
            rng.choice(neg_idx, size=n_neg, replace=True),
        ])
        yb = y[idx]
        pab, pbb = pa[idx], pb[idx]
        d_auc.append(roc_auc_score(yb, pab) - roc_auc_score(yb, pbb))
        d_auprc.append(average_precision_score(yb, pab) - average_precision_score(yb, pbb))
        e1a = compute_event1_score(yb, (pab >= thr_a).astype(np.int64))["score1_min_se_ppv"]
        e1b = compute_event1_score(yb, (pbb >= thr_b).astype(np.int64))["score1_min_se_ppv"]
        d_e1.append(e1a - e1b)
        d_brier.append(brier_score_loss(yb, pab) - brier_score_loss(yb, pbb))

    def _summ(arr: list, lower_better: bool = False) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        mean = float(a.mean())
        lo, hi = float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
        if lower_better:
            p_pos = float(np.mean(a >= 0.0))
        else:
            p_pos = float(np.mean(a <= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_pos, 1.0 - p_pos)))
        return {"mean_diff": mean, "ci95_lo": lo, "ci95_hi": hi, "p_two_sided": p_two}

    return {
        "delta_auroc": _summ(d_auc, lower_better=False),
        "delta_auprc": _summ(d_auprc, lower_better=False),
        "delta_event1": _summ(d_e1, lower_better=False),
        "delta_brier": _summ(d_brier, lower_better=True),
    }


def mondrian_conformal_triage(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Class-conditional Mondrian Conformal Prediction calibrated strictly on set-b,
    evaluated on locked set-c for ICU risk triage:
      - {0}: Auto-cleared (low mortality risk with class-conditional guarantee)
      - {1}: Immediate ICU escalation (high mortality risk)
      - {0, 1}: Ambiguous / clinician review required
    """
    y_cal = np.asarray(y_cal, dtype=np.int64)
    p_cal = np.clip(np.asarray(p_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_test = np.asarray(y_test, dtype=np.int64)
    p_test = np.clip(np.asarray(p_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    # Nonconformity score s(x, y) = 1 - P(Y = y | x)
    s0_cal = p_cal[y_cal == 0]          # 1 - (1 - p) = p
    s1_cal = 1.0 - p_cal[y_cal == 1]    # 1 - p

    n0, n1 = len(s0_cal), len(s1_cal)
    lvl0 = min(1.0, math.ceil((n0 + 1) * (1.0 - alpha)) / n0)
    lvl1 = min(1.0, math.ceil((n1 + 1) * (1.0 - alpha)) / n1)
    q0 = float(np.quantile(s0_cal, lvl0, method="higher"))
    q1 = float(np.quantile(s1_cal, lvl1, method="higher"))

    # Prediction sets on locked test set
    in_0 = p_test <= q0
    in_1 = (1.0 - p_test) <= q1

    cov_y0 = float(np.mean(in_0[y_test == 0]))
    cov_y1 = float(np.mean(in_1[y_test == 1]))
    cov_all = float(np.mean(np.where(y_test == 0, in_0, in_1)))

    set_safe = in_0 & (~in_1)
    set_crit = (~in_0) & in_1
    set_ambig = in_0 & in_1
    set_empty = (~in_0) & (~in_1)

    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "q0_cal": q0,
        "q1_cal": q1,
        "cov_y0_survivor": cov_y0,
        "cov_y1_mortality": cov_y1,
        "cov_overall": cov_all,
        "rate_singleton_safe": float(np.mean(set_safe)),
        "rate_singleton_critical": float(np.mean(set_crit)),
        "rate_ambiguous_review": float(np.mean(set_ambig)),
        "rate_empty": float(np.mean(set_empty)),
        "avg_set_size": float(np.mean(in_0.astype(np.float64) + in_1.astype(np.float64))),
        "safe_arm_mortality_rate": float(np.mean(y_test[set_safe])) if set_safe.any() else 0.0,
        "critical_arm_mortality_rate": float(np.mean(y_test[set_crit])) if set_crit.any() else 0.0,
    }
