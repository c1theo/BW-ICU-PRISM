"""Strictly causal per-patient feature and 48-hour irregular temporal tensor extractor
for the official PhysioNet / Computing in Cardiology Challenge 2012 ICU Mortality benchmark.

Zero-leakage guarantees:
1. Every patient file is parsed independently; rows with t > 48:00 (2880 min) are strictly dropped.
2. Zero Outcomes-*.txt columns (SAPS-I, SOFA, Length_of_stay, Survival) are ever read here.
3. All clinical composites and proxy acuity scores are computed strictly from 48h raw observations.
4. No cross-patient statistics (imputers/scalers) are computed here; standardization is fit
   strictly on set-a downstream.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

MAX_MINUTES_DEFAULT = 2880  # Exact 48:00 cutoff

STATIC_PARAMS = ("Age", "Gender", "Height", "ICUType")

DYNAMIC_PARAMS = (
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol",
    "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT",
    "HR", "K", "Lactate", "MAP", "MechVent", "Mg", "NIDiasABP", "NIMAP",
    "NISysABP", "Na", "PaCO2", "PaO2", "Platelets", "RespRate", "SaO2",
    "SysABP", "Temp", "TroponinI", "TroponinT", "Urine", "WBC", "Weight", "pH",
)
DYN_IDX = {p: i for i, p in enumerate(DYNAMIC_PARAMS)}

# Key vitals & labs that get full windowed + decay + curvature kinematics
RICH_KIN_PARAMS = (
    "GCS", "HR", "RespRate", "Temp", "Urine", "MAP", "SysABP", "DiasABP",
    "NIMAP", "NISysABP", "NIDiasABP", "FiO2", "PaO2", "PaCO2", "pH", "SaO2",
    "Lactate", "BUN", "Creatinine", "HCO3", "Glucose", "HCT", "K", "Na",
    "Platelets", "WBC", "Bilirubin", "Albumin", "Mg", "Weight", "MechVent",
    "Comb_SBP", "Comb_DBP", "Comb_MAP",
)

LAB_PARAMS = {
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol",
    "Creatinine", "Glucose", "HCO3", "HCT", "K", "Lactate", "Mg", "Na",
    "PaCO2", "PaO2", "Platelets", "SaO2", "TroponinI", "TroponinT", "WBC", "pH",
}

# Physiological plausibility bounds (strictly per-measurement cleaning, zero cross-patient stats)
PHYS_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Age": (15.0, 120.0),
    "Height": (50.0, 250.0),
    "Weight": (20.0, 350.0),
    "ALP": (1.0, 10000.0),
    "ALT": (1.0, 20000.0),
    "AST": (1.0, 20000.0),
    "Albumin": (0.5, 7.0),
    "BUN": (1.0, 250.0),
    "Bilirubin": (0.05, 80.0),
    "Cholesterol": (20.0, 800.0),
    "Creatinine": (0.05, 30.0),
    "DiasABP": (10.0, 200.0),
    "FiO2": (0.20, 1.0),
    "GCS": (3.0, 15.0),
    "Glucose": (10.0, 1500.0),
    "HCO3": (3.0, 60.0),
    "HCT": (5.0, 75.0),
    "HR": (10.0, 260.0),
    "K": (1.0, 12.0),
    "Lactate": (0.1, 30.0),
    "MAP": (15.0, 250.0),
    "MechVent": (0.0, 1.0),
    "Mg": (0.3, 10.0),
    "NIDiasABP": (10.0, 200.0),
    "NIMAP": (15.0, 250.0),
    "NISysABP": (20.0, 300.0),
    "Na": (100.0, 190.0),
    "PaCO2": (8.0, 150.0),
    "PaO2": (15.0, 700.0),
    "Platelets": (1.0, 2000.0),
    "RespRate": (2.0, 80.0),
    "SaO2": (30.0, 100.0),
    "SysABP": (20.0, 300.0),
    "Temp": (25.0, 45.0),
    "TroponinI": (0.0, 200.0),
    "TroponinT": (0.0, 200.0),
    "Urine": (0.0, 5000.0),
    "WBC": (0.1, 300.0),
    "pH": (6.5, 7.9),
}


def _clean_value(param: str, val: float) -> float:
    if not math.isfinite(val):
        return float("nan")
    if param == "Gender":
        return val if val in (0.0, 1.0) else float("nan")
    if param == "ICUType":
        return val if val in (1.0, 2.0, 3.0, 4.0) else float("nan")
    if param == "Temp" and 70.0 <= val <= 115.0:
        val = (val - 32.0) * (5.0 / 9.0)
    elif param == "pH" and 650.0 <= val <= 790.0:
        val = val / 100.0
    elif param == "FiO2" and 20.0 <= val <= 100.0:
        val = val / 100.0
    bounds = PHYS_BOUNDS.get(param)
    if bounds is not None:
        lo, hi = bounds
        if val < lo or val > hi:
            return float("nan")
    return val


def parse_patient_file(
    filepath: str | Path,
    max_minutes: int = MAX_MINUTES_DEFAULT,
) -> Tuple[int, Dict[str, float], Dict[str, List[Tuple[float, float]]]]:
    """Parse a single PhysioNet 2012 patient file strictly up to max_minutes (default 48:00)."""
    record_id = -1
    statics: Dict[str, float] = {p: float("nan") for p in STATIC_PARAMS}
    statics["Weight_init"] = float("nan")
    series: Dict[str, List[Tuple[float, float]]] = {}

    with open(filepath, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header:
            return record_id, statics, series
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 3:
                continue
            t_str, param, v_str = parts
            if not param:
                continue
            try:
                hh, mm = t_str.split(":")
                mins = int(hh) * 60 + int(mm)
            except ValueError:
                continue
            # STRICT CAUSALITY: reject any observation outside [0, max_minutes]
            if mins < 0 or mins > max_minutes:
                continue
            try:
                raw_v = float(v_str)
            except ValueError:
                continue
            if param == "RecordID":
                record_id = int(round(raw_v))
                continue
            val = _clean_value(param, raw_v)
            if param in STATIC_PARAMS:
                if math.isfinite(val):
                    statics[param] = val
                continue
            if param == "Weight" and mins == 0 and math.isfinite(val):
                statics["Weight_init"] = val
            if param in DYN_IDX and math.isfinite(val):
                t_hr = mins / 60.0
                if param not in series:
                    series[param] = [(t_hr, val)]
                else:
                    series[param].append((t_hr, val))

    # Ensure chronological order per parameter
    for p, pts in series.items():
        if len(pts) > 1:
            pts.sort(key=lambda x: x[0])
    return record_id, statics, series


def _ols_slope(ts: np.ndarray, vs: np.ndarray) -> float:
    if len(ts) < 2:
        return float("nan")
    dt = ts - ts.mean()
    denom = float(np.dot(dt, dt))
    if denom < 1e-6:
        return float("nan")
    return float(np.dot(dt, vs - vs.mean()) / denom)


def _exp_decay_last(ts: np.ndarray, vs: np.ndarray, t_ref: float = 48.0, tau: float = 6.0) -> float:
    if len(ts) == 0:
        return float("nan")
    w = np.exp(-np.maximum(0.0, t_ref - ts) / tau)
    ws = float(w.sum())
    if ws <= 0.0:
        return float(vs[-1])
    return float(np.dot(w, vs) / ws)


def _compute_saps1_proxy(vals: Dict[str, Tuple[float, float, float]], age: float, urine_24_min: float, mechvent: float) -> float:
    """Deterministic SAPS-I clinical proxy computed strictly from 48h patient observations."""
    score = 0.0
    if math.isfinite(age):
        if age > 75:
            score += 4
        elif age > 65:
            score += 3
        elif age > 55:
            score += 2
        elif age > 45:
            score += 1
    if "HR" in vals:
        lo, hi, _ = vals["HR"]
        s = 0
        if hi >= 180 or lo < 40:
            s = 4
        elif hi >= 140 or lo < 55:
            s = 3
        elif hi >= 110 or lo < 70:
            s = 2
        score += s
    if "Comb_SBP" in vals:
        lo, hi, _ = vals["Comb_SBP"]
        s = 0
        if lo < 55 or hi >= 190:
            s = 4
        elif lo < 80 or hi >= 150:
            s = 2
        score += s
    if "Temp" in vals:
        lo, hi, _ = vals["Temp"]
        if hi >= 41.0 or lo < 30.0:
            score += 4
        elif hi >= 39.0 or lo < 32.0:
            score += 3
        elif lo < 34.0:
            score += 2
        elif hi >= 38.5 or lo < 36.0:
            score += 1
    if "RespRate" in vals:
        lo, hi, _ = vals["RespRate"]
        if hi >= 50 or lo < 6:
            score += 4
        elif hi >= 35:
            score += 3
        elif hi >= 25 or lo < 10:
            score += 1
    if mechvent > 0.5:
        score += 3
    if math.isfinite(urine_24_min):
        if urine_24_min < 200:
            score += 4
        elif urine_24_min < 500:
            score += 3
        elif urine_24_min < 700:
            score += 2
        elif urine_24_min >= 5000:
            score += 2
    if "BUN" in vals:
        _, hi, _ = vals["BUN"]
        if hi >= 154:
            score += 4
        elif hi >= 100:
            score += 3
        elif hi >= 49:
            score += 2
        elif hi >= 21:
            score += 1
    if "HCT" in vals:
        lo, hi, _ = vals["HCT"]
        if hi >= 60 or lo < 20:
            score += 4
        elif hi >= 50 or lo < 30:
            score += 2
        elif hi >= 46:
            score += 1
    if "WBC" in vals:
        lo, hi, _ = vals["WBC"]
        if hi >= 40 or lo < 1:
            score += 4
        elif hi >= 20 or lo < 3:
            score += 2
        elif hi >= 15:
            score += 1
    if "Glucose" in vals:
        lo, hi, _ = vals["Glucose"]
        if hi >= 800 or lo < 29:
            score += 4
        elif hi >= 500 or lo < 50:
            score += 3
        elif hi >= 250 or lo < 70:
            score += 1
    if "K" in vals:
        lo, hi, _ = vals["K"]
        if hi >= 7.0 or lo < 2.5:
            score += 4
        elif hi >= 6.0:
            score += 3
        elif lo < 3.0:
            score += 2
        elif hi >= 5.5 or lo < 3.5:
            score += 1
    if "Na" in vals:
        lo, hi, _ = vals["Na"]
        if hi >= 180 or lo < 110:
            score += 4
        elif hi >= 161 or lo < 120:
            score += 3
        elif hi >= 156 or lo < 125:
            score += 2
        elif hi >= 151 or lo < 130:
            score += 1
    if "HCO3" in vals:
        lo, hi, _ = vals["HCO3"]
        if lo < 5:
            score += 4
        elif lo < 10 or hi >= 40:
            score += 3
        elif lo < 20 or hi >= 30:
            score += 1
    if "GCS" in vals:
        lo, _, _ = vals["GCS"]
        if lo <= 3:
            score += 4
        elif lo <= 6:
            score += 3
        elif lo <= 9:
            score += 2
        elif lo <= 12:
            score += 1
    return score


def _compute_sofa_window(
    pf_min: float,
    plt_min: float,
    bili_max: float,
    map_min: float,
    gcs_min: float,
    creat_max: float,
    urine_24: float,
) -> float:
    s = 0.0
    if math.isfinite(pf_min):
        if pf_min < 100:
            s += 4
        elif pf_min < 200:
            s += 3
        elif pf_min < 300:
            s += 2
        elif pf_min < 400:
            s += 1
    if math.isfinite(plt_min):
        if plt_min < 20:
            s += 4
        elif plt_min < 50:
            s += 3
        elif plt_min < 100:
            s += 2
        elif plt_min < 150:
            s += 1
    if math.isfinite(bili_max):
        if bili_max >= 12.0:
            s += 4
        elif bili_max >= 6.0:
            s += 3
        elif bili_max >= 2.0:
            s += 2
        elif bili_max >= 1.2:
            s += 1
    if math.isfinite(map_min):
        if map_min < 55:
            s += 3
        elif map_min < 65:
            s += 2
        elif map_min < 70:
            s += 1
    if math.isfinite(gcs_min):
        if gcs_min < 6:
            s += 4
        elif gcs_min <= 9:
            s += 3
        elif gcs_min <= 12:
            s += 2
        elif gcs_min <= 14:
            s += 1
    r_s = 0
    if math.isfinite(creat_max):
        if creat_max >= 5.0:
            r_s = 4
        elif creat_max >= 3.5:
            r_s = 3
        elif creat_max >= 2.0:
            r_s = 2
        elif creat_max >= 1.2:
            r_s = 1
    if math.isfinite(urine_24):
        if urine_24 < 200:
            r_s = max(r_s, 4)
        elif urine_24 < 500:
            r_s = max(r_s, 3)
    s += r_s
    return s


def _pair_nearest(
    pts_a: List[Tuple[float, float]],
    pts_b: List[Tuple[float, float]],
    max_dt_hr: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match observations in A with nearest-in-time observation in B within max_dt_hr."""
    if not pts_a or not pts_b:
        return np.empty(0), np.empty(0), np.empty(0)
    tb = np.array([x[0] for x in pts_b], dtype=np.float64)
    vb = np.array([x[1] for x in pts_b], dtype=np.float64)
    out_t, out_a, out_b = [], [], []
    for ta, va in pts_a:
        idx = int(np.searchsorted(tb, ta))
        best_j = -1
        best_dt = max_dt_hr + 1.0
        for j in (idx - 1, idx):
            if 0 <= j < len(tb):
                dt = abs(tb[j] - ta)
                if dt < best_dt:
                    best_dt = dt
                    best_j = j
        if best_j >= 0 and best_dt <= max_dt_hr:
            out_t.append(ta)
            out_a.append(va)
            out_b.append(vb[best_j])
    return np.array(out_t), np.array(out_a), np.array(out_b)


def extract_patient_features_and_tensor(
    filepath: str | Path,
    max_minutes: int = MAX_MINUTES_DEFAULT,
) -> Tuple[int, Dict[str, float], np.ndarray, np.ndarray]:
    """Extract strictly causal tabular features + (48, 37, 3) hourly irregular tensor for one patient."""
    record_id, statics, series = parse_patient_file(filepath, max_minutes=max_minutes)
    feats: Dict[str, float] = {}

    # --- 1. Static Context (`stat_*`) ---
    age = statics["Age"]
    gender = statics["Gender"]
    height = statics["Height"]
    icu_type = statics["ICUType"]
    w_init = statics["Weight_init"]
    if not math.isfinite(w_init) and "Weight" in series and series["Weight"]:
        w_init = series["Weight"][0][1]
    bmi = w_init / ((height / 100.0) ** 2) if (math.isfinite(w_init) and math.isfinite(height) and height > 50) else float("nan")

    feats["stat_age"] = age
    feats["stat_age_sq"] = age * age if math.isfinite(age) else float("nan")
    feats["stat_gender"] = gender
    feats["stat_height"] = height
    feats["stat_weight_init"] = w_init
    feats["stat_bmi"] = bmi
    feats["stat_icu_type"] = icu_type
    for k in (1, 2, 3, 4):
        feats[f"stat_icu_{k}"] = 1.0 if icu_type == float(k) else 0.0
    feats["stat_has_art_line"] = 1.0 if ("SysABP" in series or "MAP" in series or "DiasABP" in series) else 0.0
    feats["stat_has_mechvent"] = 1.0 if ("MechVent" in series and any(v > 0.5 for _, v in series["MechVent"])) else 0.0
    feats["stat_has_lactate"] = 1.0 if "Lactate" in series else 0.0
    feats["stat_has_troponin"] = 1.0 if ("TroponinI" in series or "TroponinT" in series) else 0.0
    feats["stat_has_abg"] = 1.0 if ("PaO2" in series or "pH" in series) else 0.0
    feats["stat_has_bili"] = 1.0 if "Bilirubin" in series else 0.0

    # Unified arterial + non-invasive blood pressure channels
    comb_series: Dict[str, List[Tuple[float, float]]] = dict(series)
    for cname, art, ni in (
        ("Comb_SBP", "SysABP", "NISysABP"),
        ("Comb_DBP", "DiasABP", "NIDiasABP"),
        ("Comb_MAP", "MAP", "NIMAP"),
    ):
        pts = []
        if art in series:
            pts.extend(series[art])
        if ni in series:
            pts.extend(series[ni])
        if pts:
            pts.sort(key=lambda x: x[0])
            comb_series[cname] = pts

    # --- 2. Irregular-Timestamp Physiological Trajectory Kinematics (`kin_*`) ---
    summary_minmax: Dict[str, Tuple[float, float, float]] = {}
    for p in list(DYNAMIC_PARAMS) + ["Comb_SBP", "Comb_DBP", "Comb_MAP"]:
        pts = comb_series.get(p)
        is_rich = p in RICH_KIN_PARAMS
        if not pts:
            feats[f"kin_{p}_last"] = float("nan")
            feats[f"kin_{p}_min"] = float("nan")
            feats[f"kin_{p}_max"] = float("nan")
            feats[f"kin_{p}_mean"] = float("nan")
            feats[f"kin_{p}_first"] = float("nan")
            feats[f"kin_{p}_delta"] = float("nan")
            if is_rich:
                for suf in (
                    "std", "median", "iqr", "range", "slope", "accel",
                    "mean_0_24", "mean_24_48", "shift_late_early",
                    "last12_mean", "last12_min", "last12_max", "exp_decay_6h",
                ):
                    feats[f"kin_{p}_{suf}"] = float("nan")
            continue

        ts = np.array([x[0] for x in pts], dtype=np.float64)
        vs = np.array([x[1] for x in pts], dtype=np.float64)
        v_first = float(vs[0])
        v_last = float(vs[-1])
        v_min = float(vs.min())
        v_max = float(vs.max())
        v_mean = float(vs.mean())
        summary_minmax[p] = (v_min, v_max, v_last)

        feats[f"kin_{p}_last"] = v_last
        feats[f"kin_{p}_min"] = v_min
        feats[f"kin_{p}_max"] = v_max
        feats[f"kin_{p}_mean"] = v_mean
        feats[f"kin_{p}_first"] = v_first
        feats[f"kin_{p}_delta"] = v_last - v_first

        if is_rich:
            feats[f"kin_{p}_std"] = float(vs.std()) if len(vs) > 1 else 0.0
            q25, q50, q75 = np.percentile(vs, [25, 50, 75])
            feats[f"kin_{p}_median"] = float(q50)
            feats[f"kin_{p}_iqr"] = float(q75 - q25)
            feats[f"kin_{p}_range"] = v_max - v_min
            slope_all = _ols_slope(ts, vs)
            feats[f"kin_{p}_slope"] = slope_all

            m_early = ts < 24.0
            m_late = ts >= 24.0
            m_l12 = ts >= 36.0
            mean_e = float(vs[m_early].mean()) if m_early.any() else float("nan")
            mean_l = float(vs[m_late].mean()) if m_late.any() else float("nan")
            feats[f"kin_{p}_mean_0_24"] = mean_e
            feats[f"kin_{p}_mean_24_48"] = mean_l
            feats[f"kin_{p}_shift_late_early"] = (mean_l - mean_e) if (math.isfinite(mean_l) and math.isfinite(mean_e)) else float("nan")
            feats[f"kin_{p}_last12_mean"] = float(vs[m_l12].mean()) if m_l12.any() else float("nan")
            feats[f"kin_{p}_last12_min"] = float(vs[m_l12].min()) if m_l12.any() else float("nan")
            feats[f"kin_{p}_last12_max"] = float(vs[m_l12].max()) if m_l12.any() else float("nan")
            feats[f"kin_{p}_exp_decay_6h"] = _exp_decay_last(ts, vs, t_ref=48.0, tau=6.0)

            slope_e = _ols_slope(ts[m_early], vs[m_early]) if m_early.sum() >= 2 else float("nan")
            slope_l = _ols_slope(ts[m_late], vs[m_late]) if m_late.sum() >= 2 else float("nan")
            if math.isfinite(slope_e) and math.isfinite(slope_l):
                feats[f"kin_{p}_accel"] = slope_l - slope_e
            else:
                feats[f"kin_{p}_accel"] = float("nan")

    # Abnormal dwell fractions (kinematics)
    def _frac(param: str, cond) -> float:
        pts = comb_series.get(param)
        if not pts:
            return float("nan")
        vs = np.array([x[1] for x in pts], dtype=np.float64)
        return float(np.mean(cond(vs)))

    feats["kin_gcs_le8_frac"] = _frac("GCS", lambda v: v <= 8.0)
    feats["kin_gcs_eq15_frac"] = _frac("GCS", lambda v: v >= 15.0)
    feats["kin_map_lt65_frac"] = _frac("Comb_MAP", lambda v: v < 65.0)
    feats["kin_sbp_lt90_frac"] = _frac("Comb_SBP", lambda v: v < 90.0)
    feats["kin_hr_gt110_frac"] = _frac("HR", lambda v: v > 110.0)
    feats["kin_lactate_gt2_frac"] = _frac("Lactate", lambda v: v > 2.0)
    feats["kin_lactate_gt4_frac"] = _frac("Lactate", lambda v: v > 4.0)
    feats["kin_ph_lt725_frac"] = _frac("pH", lambda v: v < 7.25)
    feats["kin_temp_abn_frac"] = _frac("Temp", lambda v: (v < 36.0) | (v > 38.5))
    feats["kin_sao2_lt92_frac"] = _frac("SaO2", lambda v: v < 92.0)

    # --- 3. Clinical Composites & Deterministic Organ-Failure Proxies (`clin_*`) ---
    # Shock Index (HR / Comb_SBP) & Modified Shock Index (HR / Comb_MAP)
    for cname, bp_key in (("shock_idx", "Comb_SBP"), ("mod_shock_idx", "Comb_MAP")):
        t_m, hr_m, bp_m = _pair_nearest(comb_series.get("HR", []), comb_series.get(bp_key, []), max_dt_hr=1.5)
        if len(t_m) > 0:
            si = hr_m / np.maximum(bp_m, 15.0)
            feats[f"clin_{cname}_last"] = float(si[-1])
            feats[f"clin_{cname}_max"] = float(si.max())
            feats[f"clin_{cname}_mean"] = float(si.mean())
            feats[f"clin_{cname}_delta"] = float(si[-1] - si[0])
            feats[f"clin_{cname}_slope"] = _ols_slope(t_m, si)
            m24 = t_m >= 24.0
            feats[f"clin_{cname}_late_max"] = float(si[m24].max()) if m24.any() else float("nan")
        else:
            for suf in ("last", "max", "mean", "delta", "slope", "late_max"):
                feats[f"clin_{cname}_{suf}"] = float("nan")

    # Pulse Pressure (Comb_SBP - Comb_DBP)
    t_pp, sbp_pp, dbp_pp = _pair_nearest(comb_series.get("Comb_SBP", []), comb_series.get("Comb_DBP", []), max_dt_hr=0.5)
    if len(t_pp) > 0:
        pp = sbp_pp - dbp_pp
        feats["clin_pp_last"] = float(pp[-1])
        feats["clin_pp_min"] = float(pp.min())
        feats["clin_pp_mean"] = float(pp.mean())
        feats["clin_ppp_last"] = float(pp[-1] / max(sbp_pp[-1], 20.0))
    else:
        feats["clin_pp_last"] = feats["clin_pp_min"] = feats["clin_pp_mean"] = feats["clin_ppp_last"] = float("nan")

    # PaO2 / FiO2 oxygenation ratio (P/F ratio)
    t_pf, pao2_m, fio2_m = _pair_nearest(series.get("PaO2", []), series.get("FiO2", []), max_dt_hr=4.0)
    if len(t_pf) > 0:
        pf = pao2_m / np.maximum(fio2_m, 0.21)
        feats["clin_pf_min"] = float(pf.min())
        feats["clin_pf_last"] = float(pf[-1])
        feats["clin_pf_mean"] = float(pf.mean())
        feats["clin_pf_delta"] = float(pf[-1] - pf[0])
        m_pf_e = t_pf < 24.0
        m_pf_l = t_pf >= 24.0
        pf_min_e = float(pf[m_pf_e].min()) if m_pf_e.any() else float("nan")
        pf_min_l = float(pf[m_pf_l].min()) if m_pf_l.any() else float("nan")
    else:
        # Fallback: PaO2 / 0.21 if FiO2 not charted
        if "PaO2" in series and series["PaO2"]:
            pao2_vals = np.array([x[1] for x in series["PaO2"]], dtype=np.float64)
            pao2_ts = np.array([x[0] for x in series["PaO2"]], dtype=np.float64)
            pf_fb = pao2_vals / 0.21
            feats["clin_pf_min"] = float(pf_fb.min())
            feats["clin_pf_last"] = float(pf_fb[-1])
            feats["clin_pf_mean"] = float(pf_fb.mean())
            feats["clin_pf_delta"] = float(pf_fb[-1] - pf_fb[0])
            pf_min_e = float(pf_fb[pao2_ts < 24.0].min()) if (pao2_ts < 24.0).any() else float("nan")
            pf_min_l = float(pf_fb[pao2_ts >= 24.0].min()) if (pao2_ts >= 24.0).any() else float("nan")
        else:
            feats["clin_pf_min"] = feats["clin_pf_last"] = feats["clin_pf_mean"] = feats["clin_pf_delta"] = float("nan")
            pf_min_e = pf_min_l = float("nan")

    # Urine output volume & oliguria kinetics
    u_pts = series.get("Urine", [])
    if u_pts:
        u_ts = np.array([x[0] for x in u_pts], dtype=np.float64)
        u_vs = np.array([x[1] for x in u_pts], dtype=np.float64)
        u_sum_48 = float(u_vs.sum())
        u_sum_0_24 = float(u_vs[u_ts < 24.0].sum())
        u_sum_24_48 = float(u_vs[u_ts >= 24.0].sum())
        u_sum_last12 = float(u_vs[u_ts >= 36.0].sum())
        u_sum_last6 = float(u_vs[u_ts >= 42.0].sum())
        u_span = max(float(u_ts[-1] - u_ts[0]), 1.0)
        feats["clin_urine_sum_48h"] = u_sum_48
        feats["clin_urine_log_sum_48h"] = math.log1p(max(0.0, u_sum_48))
        feats["clin_urine_sum_0_24h"] = u_sum_0_24
        feats["clin_urine_sum_24_48h"] = u_sum_24_48
        feats["clin_urine_sum_last12h"] = u_sum_last12
        feats["clin_urine_sum_last6h"] = u_sum_last6
        feats["clin_urine_rate_hr"] = u_sum_48 / u_span
        feats["clin_urine_late_early_ratio"] = (u_sum_24_48 + 50.0) / (u_sum_0_24 + 50.0)
        feats["clin_urine_ml_kg_hr"] = (u_sum_48 / (48.0 * w_init)) if (math.isfinite(w_init) and w_init > 20) else float("nan")
        feats["clin_urine_zero_frac"] = float(np.mean(u_vs <= 5.0))
        u_24_min = min(u_sum_0_24, u_sum_24_48) if (u_ts < 24.0).any() and (u_ts >= 24.0).any() else u_sum_48 / 2.0
    else:
        for k in (
            "clin_urine_sum_48h", "clin_urine_log_sum_48h", "clin_urine_sum_0_24h",
            "clin_urine_sum_24_48h", "clin_urine_sum_last12h", "clin_urine_sum_last6h",
            "clin_urine_rate_hr", "clin_urine_late_early_ratio", "clin_urine_ml_kg_hr",
            "clin_urine_zero_frac",
        ):
            feats[k] = float("nan")
        u_sum_0_24 = u_sum_24_48 = u_24_min = float("nan")

    # Renal & Hepatic ratios
    bun_last = feats["kin_BUN_last"]
    creat_last = feats["kin_Creatinine_last"]
    feats["clin_bun_creat_ratio"] = (bun_last / creat_last) if (math.isfinite(bun_last) and math.isfinite(creat_last) and creat_last > 0.05) else float("nan")
    feats["clin_log_bun_max"] = math.log1p(feats["kin_BUN_max"]) if math.isfinite(feats["kin_BUN_max"]) else float("nan")
    feats["clin_log_creat_max"] = math.log1p(feats["kin_Creatinine_max"]) if math.isfinite(feats["kin_Creatinine_max"]) else float("nan")
    feats["clin_log_bili_max"] = math.log1p(feats["kin_Bilirubin_max"]) if math.isfinite(feats["kin_Bilirubin_max"]) else float("nan")
    feats["clin_log_lactate_max"] = math.log1p(feats["kin_Lactate_max"]) if math.isfinite(feats["kin_Lactate_max"]) else float("nan")
    ast_l, alt_l = feats["kin_AST_last"], feats["kin_ALT_last"]
    feats["clin_ast_alt_ratio"] = (ast_l / alt_l) if (math.isfinite(ast_l) and math.isfinite(alt_l) and alt_l > 1.0) else float("nan")
    feats["clin_gcs_recovery"] = (feats["kin_GCS_last"] - feats["kin_GCS_min"]) if (math.isfinite(feats["kin_GCS_last"]) and math.isfinite(feats["kin_GCS_min"])) else float("nan")
    feats["clin_gcs_age_interaction"] = (age / max(feats["kin_GCS_last"], 3.0)) if (math.isfinite(age) and math.isfinite(feats["kin_GCS_last"])) else float("nan")

    # Deterministic 48h Acuity Subscores (strictly from 48h raw data!)
    feats["clin_proxy_saps1"] = _compute_saps1_proxy(summary_minmax, age, u_24_min, feats["stat_has_mechvent"])

    def _win_stat(p: str, t_lo: float, t_hi: float, fn) -> float:
        pts = comb_series.get(p)
        if not pts:
            return float("nan")
        vals = [v for t, v in pts if t_lo <= t < t_hi]
        return float(fn(vals)) if vals else float("nan")

    sofa_all = _compute_sofa_window(
        feats["clin_pf_min"],
        feats["kin_Platelets_min"],
        feats["kin_Bilirubin_max"],
        feats["kin_Comb_MAP_min"],
        feats["kin_GCS_min"],
        feats["kin_Creatinine_max"],
        u_24_min,
    )
    sofa_e = _compute_sofa_window(
        pf_min_e,
        _win_stat("Platelets", 0.0, 24.0, min),
        _win_stat("Bilirubin", 0.0, 24.0, max),
        _win_stat("Comb_MAP", 0.0, 24.0, min),
        _win_stat("GCS", 0.0, 24.0, min),
        _win_stat("Creatinine", 0.0, 24.0, max),
        u_sum_0_24,
    )
    sofa_l = _compute_sofa_window(
        pf_min_l,
        _win_stat("Platelets", 24.0, 48.01, min),
        _win_stat("Bilirubin", 24.0, 48.01, max),
        _win_stat("Comb_MAP", 24.0, 48.01, min),
        _win_stat("GCS", 24.0, 48.01, min),
        _win_stat("Creatinine", 24.0, 48.01, max),
        u_sum_24_48,
    )
    feats["clin_proxy_sofa_48h"] = sofa_all
    feats["clin_proxy_sofa_0_24h"] = sofa_e
    feats["clin_proxy_sofa_24_48h"] = sofa_l
    feats["clin_proxy_sofa_delta"] = sofa_l - sofa_e

    # qSOFA proxy (RR >= 22, SBP <= 100, GCS < 15)
    qsofa = 0.0
    if math.isfinite(feats["kin_RespRate_last"]) and feats["kin_RespRate_last"] >= 22:
        qsofa += 1.0
    if math.isfinite(feats["kin_Comb_SBP_last"]) and feats["kin_Comb_SBP_last"] <= 100:
        qsofa += 1.0
    if math.isfinite(feats["kin_GCS_last"]) and feats["kin_GCS_last"] < 15:
        qsofa += 1.0
    feats["clin_proxy_qsofa_last"] = qsofa

    # --- 4. Informative Clinical Missingness-Intensity Process (`miss_*`) ---
    total_obs = 0
    total_obs_e = 0
    total_obs_l = 0
    lab_obs_e = 0
    lab_obs_l = 0
    bins_6h = np.zeros(8, dtype=np.float64)
    unique_measured = 0
    unique_last12 = 0
    last_event_hr = 0.0

    for p in DYNAMIC_PARAMS:
        pts = series.get(p)
        if not pts:
            feats[f"miss_{p}_n_obs"] = 0.0
            feats[f"miss_{p}_is_meas"] = 0.0
            feats[f"miss_{p}_t_last"] = float("nan")
            feats[f"miss_{p}_since_last"] = 48.0
            feats[f"miss_{p}_escal"] = 1.0
            continue
        ts = np.array([x[0] for x in pts], dtype=np.float64)
        n = len(ts)
        n_e = int(np.sum(ts < 24.0))
        n_l = n - n_e
        total_obs += n
        total_obs_e += n_e
        total_obs_l += n_l
        if p in LAB_PARAMS:
            lab_obs_e += n_e
            lab_obs_l += n_l
        unique_measured += 1
        if ts[-1] >= 36.0:
            unique_last12 += 1
        if ts[-1] > last_event_hr:
            last_event_hr = float(ts[-1])
        b_idx = np.clip((ts // 6.0).astype(np.int32), 0, 7)
        for bi in b_idx:
            bins_6h[bi] += 1.0

        feats[f"miss_{p}_n_obs"] = math.log1p(n)
        feats[f"miss_{p}_is_meas"] = 1.0
        feats[f"miss_{p}_t_last"] = float(ts[-1])
        feats[f"miss_{p}_since_last"] = 48.0 - float(ts[-1])
        feats[f"miss_{p}_escal"] = (n_l + 0.5) / (n_e + 0.5)

    feats["miss_total_obs_log"] = math.log1p(total_obs)
    feats["miss_total_obs_0_24"] = math.log1p(total_obs_e)
    feats["miss_total_obs_24_48"] = math.log1p(total_obs_l)
    feats["miss_total_escal_ratio"] = (total_obs_l + 5.0) / (total_obs_e + 5.0)
    feats["miss_lab_obs_0_24"] = math.log1p(lab_obs_e)
    feats["miss_lab_obs_24_48"] = math.log1p(lab_obs_l)
    feats["miss_lab_escal_ratio"] = (lab_obs_l + 2.0) / (lab_obs_e + 2.0)
    feats["miss_unique_params"] = float(unique_measured)
    feats["miss_unique_last12"] = float(unique_last12)
    feats["miss_last_event_hr"] = last_event_hr
    feats["miss_time_since_any_obs"] = 48.0 - last_event_hr
    for bi in range(8):
        feats[f"miss_bin6h_{bi}"] = math.log1p(bins_6h[bi])
    feats["miss_late_bin_ratio"] = (bins_6h[6] + bins_6h[7] + 2.0) / (bins_6h[0] + bins_6h[1] + 2.0)

    # --- 5. Regularized 48-Hour 3-Channel Temporal Tensor (48, 37, 3) ---
    # Ch 0: raw observed value (NaN where unobserved; standardized using set-a stats downstream!)
    # Ch 1: binary mask (1 if observed in that hour)
    # Ch 2: elapsed hours since last real observation / 48.0 (for GRU-D decay)
    n_dyn = len(DYNAMIC_PARAMS)
    t_val = np.full((48, n_dyn), np.nan, dtype=np.float32)
    t_msk = np.zeros((48, n_dyn), dtype=np.float32)
    t_dt = np.zeros((48, n_dyn), dtype=np.float32)

    for j, p in enumerate(DYNAMIC_PARAMS):
        pts = series.get(p)
        if pts:
            # Take last observation within each 1-hour bucket [h, h+1); 48.0 -> bucket 47
            for t_hr, val in pts:
                h = min(47, max(0, int(t_hr)))
                t_val[h, j] = float(val)
                t_msk[h, j] = 1.0
        # Compute elapsed time since last observed hour
        dt = 0.0
        for h in range(48):
            if h == 0:
                dt = 0.0 if t_msk[h, j] > 0.5 else 1.0
            else:
                dt = 0.0 if t_msk[h, j] > 0.5 else (dt + 1.0)
            t_dt[h, j] = dt / 48.0

    tensor_raw = np.stack([t_val, t_msk, t_dt], axis=-1)  # (48, 37, 3)
    # Compact static + monitoring context vector for neural network conditioning
    static_vec = np.array([
        age if math.isfinite(age) else np.nan,
        gender if math.isfinite(gender) else np.nan,
        height if math.isfinite(height) else np.nan,
        w_init if math.isfinite(w_init) else np.nan,
        bmi if math.isfinite(bmi) else np.nan,
        feats["stat_icu_1"], feats["stat_icu_2"], feats["stat_icu_3"], feats["stat_icu_4"],
        feats["stat_has_art_line"], feats["stat_has_mechvent"],
        feats["stat_has_lactate"], feats["stat_has_troponin"], feats["stat_has_abg"],
        feats["clin_proxy_saps1"], feats["clin_proxy_sofa_48h"],
        feats["clin_proxy_sofa_delta"], feats["clin_proxy_qsofa_last"],
        feats["miss_total_obs_log"], feats["miss_total_escal_ratio"],
        feats["miss_lab_escal_ratio"], feats["miss_time_since_any_obs"],
    ], dtype=np.float32)

    return record_id, feats, tensor_raw, static_vec


def load_split(
    data_dir: str | Path,
    split_name: str,
    max_minutes: int = MAX_MINUTES_DEFAULT,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load an entire official PhysioNet 2012 split ('a', 'b', or 'c') strictly matching Outcomes-{split}.txt."""
    base = Path(data_dir)
    outcomes = pd.read_csv(base / f"Outcomes-{split_name}.txt")
    record_ids = outcomes["RecordID"].to_numpy(dtype=np.int64)
    y = outcomes["In-hospital_death"].to_numpy(dtype=np.int64)
    split_folder = base / f"set-{split_name}"

    rows: List[Dict[str, float]] = []
    tensors: List[np.ndarray] = []
    statics_list: List[np.ndarray] = []

    for rid in record_ids:
        fp = split_folder / f"{int(rid)}.txt"
        parsed_id, feats, tensor_raw, static_vec = extract_patient_features_and_tensor(fp, max_minutes=max_minutes)
        if parsed_id != int(rid):
            raise ValueError(f"RecordID mismatch in {fp}: expected {rid}, got {parsed_id}")
        rows.append(feats)
        tensors.append(tensor_raw)
        statics_list.append(static_vec)

    df = pd.DataFrame(rows)
    # Deterministic sorted column order
    df = df.reindex(sorted(df.columns), axis=1)
    X_tensor = np.stack(tensors, axis=0)  # (N, 48, 37, 3)
    X_static = np.stack(statics_list, axis=0)  # (N, 22)
    return df, y, record_ids, X_tensor, X_static
