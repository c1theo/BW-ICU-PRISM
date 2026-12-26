"""Master BW-ICU-PRISM Training, Causal Ablation, 5-Family Stacking, Calibration,
Mondrian Conformal ICU Risk Triage, and Locked set-c Evaluation Pipeline.

Official PhysioNet / Computing in Cardiology Challenge 2012 Protocol:
  - set-a (4,000 patients): STRICT TRAINING SET (5-fold internal CV for base learners,
    zero peek at set-b or set-c for training, early stopping, feature selection, or scaling).
  - set-b (4,000 patients): STRICT VALIDATION / CALIBRATION SET (simplex stacking weights,
    Platt/temperature calibration, Event-1 decision threshold, Mondrian conformal quantiles).
  - set-c (4,000 patients): 100% LOCKED TEST SET (evaluated once after freezing all parameters).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier

from icu_features import load_split
from icu_metrics import (
    apply_platt_temperature,
    delong_paired_test,
    evaluate_predictions,
    fit_platt_temperature,
    mondrian_conformal_triage,
    paired_bootstrap_compare,
    tune_event1_threshold,
)
from icu_temporal_net import train_eval_temporal_fold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
RES_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def load_or_extract_splits() -> dict:
    cache_npz = CACHE_DIR / "physionet2012_tensors.npz"
    if (
        cache_npz.exists()
        and (CACHE_DIR / "set_a_feats.parquet").exists()
        and (CACHE_DIR / "set_b_feats.parquet").exists()
        and (CACHE_DIR / "set_c_feats.parquet").exists()
    ):
        print("[CACHE] Loading cached strictly-causal features & 48h tensors...")
        df_a = pd.read_parquet(CACHE_DIR / "set_a_feats.parquet")
        df_b = pd.read_parquet(CACHE_DIR / "set_b_feats.parquet")
        df_c = pd.read_parquet(CACHE_DIR / "set_c_feats.parquet")
        npz = np.load(cache_npz)
        return {
            "df_a": df_a, "df_b": df_b, "df_c": df_c,
            "y_a": npz["y_a"], "y_b": npz["y_b"], "y_c": npz["y_c"],
            "id_a": npz["id_a"], "id_b": npz["id_b"], "id_c": npz["id_c"],
            "T_a": npz["T_a"], "T_b": npz["T_b"], "T_c": npz["T_c"],
            "S_a": npz["S_a"], "S_b": npz["S_b"], "S_c": npz["S_c"],
        }

    t0 = time.time()
    print("[EXTRACT] Extracting strictly causal <=48:00 features & 48h tensors for set-a, set-b, set-c...")
    df_a, y_a, id_a, T_a, S_a = load_split(DATA_DIR, "a")
    print(f"  set-a: {df_a.shape}, deaths={y_a.sum()} ({y_a.mean()*100:.2f}%), {time.time()-t0:.1f}s")
    df_b, y_b, id_b, T_b, S_b = load_split(DATA_DIR, "b")
    print(f"  set-b: {df_b.shape}, deaths={y_b.sum()} ({y_b.mean()*100:.2f}%), {time.time()-t0:.1f}s")
    df_c, y_c, id_c, T_c, S_c = load_split(DATA_DIR, "c")
    print(f"  set-c: {df_c.shape}, deaths={y_c.sum()} ({y_c.mean()*100:.2f}%), {time.time()-t0:.1f}s")

    # Assert exact zero RecordID overlap across all 3 official splits
    assert len(set(id_a) & set(id_b)) == 0
    assert len(set(id_a) & set(id_c)) == 0
    assert len(set(id_b) & set(id_c)) == 0

    df_a.to_parquet(CACHE_DIR / "set_a_feats.parquet", index=False)
    df_b.to_parquet(CACHE_DIR / "set_b_feats.parquet", index=False)
    df_c.to_parquet(CACHE_DIR / "set_c_feats.parquet", index=False)
    np.savez_compressed(
        cache_npz,
        y_a=y_a, y_b=y_b, y_c=y_c,
        id_a=id_a, id_b=id_b, id_c=id_c,
        T_a=T_a, T_b=T_b, T_c=T_c,
        S_a=S_a, S_b=S_b, S_c=S_c,
    )
    return {
        "df_a": df_a, "df_b": df_b, "df_c": df_c,
        "y_a": y_a, "y_b": y_b, "y_c": y_c,
        "id_a": id_a, "id_b": id_b, "id_c": id_c,
        "T_a": T_a, "T_b": T_b, "T_c": T_c,
        "S_a": S_a, "S_b": S_b, "S_c": S_c,
    }


def fit_cv_lgbm(
    X_a: np.ndarray, y_a: np.ndarray,
    X_b: np.ndarray, X_c: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    seeds: Tuple[int, ...] = (42, 137),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    oof = np.zeros(len(y_a), dtype=np.float64)
    pb = np.zeros(len(X_b), dtype=np.float64)
    pc = np.zeros(len(X_c), dtype=np.float64)
    imp = np.zeros(X_a.shape[1], dtype=np.float64)
    n_tot = len(folds) * len(seeds)

    for s in seeds:
        oof_s = np.zeros(len(y_a), dtype=np.float64)
        for tr_idx, va_idx in folds:
            model = lgb.LGBMClassifier(
                n_estimators=2000,
                learning_rate=0.02,
                num_leaves=31,
                max_depth=6,
                min_child_samples=35,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.45,
                reg_alpha=1.5,
                reg_lambda=5.0,
                random_state=s,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_a[tr_idx], y_a[tr_idx],
                eval_set=[(X_a[va_idx], y_a[va_idx])],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            oof_s[va_idx] = model.predict_proba(X_a[va_idx])[:, 1]
            pb += model.predict_proba(X_b)[:, 1] / n_tot
            pc += model.predict_proba(X_c)[:, 1] / n_tot
            imp += model.booster_.feature_importance(importance_type="gain") / n_tot
        oof += oof_s / len(seeds)
    return oof, pb, pc, imp


def fit_cv_catboost(
    X_a: np.ndarray, y_a: np.ndarray,
    X_b: np.ndarray, X_c: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    seeds: Tuple[int, ...] = (42, 137),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    oof = np.zeros(len(y_a), dtype=np.float64)
    pb = np.zeros(len(X_b), dtype=np.float64)
    pc = np.zeros(len(X_c), dtype=np.float64)
    n_tot = len(folds) * len(seeds)

    for s in seeds:
        oof_s = np.zeros(len(y_a), dtype=np.float64)
        for tr_idx, va_idx in folds:
            model = CatBoostClassifier(
                iterations=2500,
                learning_rate=0.025,
                depth=6,
                l2_leaf_reg=6.0,
                rsm=0.50,
                subsample=0.80,
                random_seed=s,
                eval_metric="AUC",
                early_stopping_rounds=100,
                thread_count=-1,
                verbose=False,
            )
            model.fit(X_a[tr_idx], y_a[tr_idx], eval_set=(X_a[va_idx], y_a[va_idx]), use_best_model=True)
            oof_s[va_idx] = model.predict_proba(X_a[va_idx])[:, 1]
            pb += model.predict_proba(X_b)[:, 1] / n_tot
            pc += model.predict_proba(X_c)[:, 1] / n_tot
        oof += oof_s / len(seeds)
    return oof, pb, pc


def fit_cv_xgboost(
    X_a: np.ndarray, y_a: np.ndarray,
    X_b: np.ndarray, X_c: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    seeds: Tuple[int, ...] = (42, 137),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    oof = np.zeros(len(y_a), dtype=np.float64)
    pb = np.zeros(len(X_b), dtype=np.float64)
    pc = np.zeros(len(X_c), dtype=np.float64)
    n_tot = len(folds) * len(seeds)

    for s in seeds:
        oof_s = np.zeros(len(y_a), dtype=np.float64)
        for tr_idx, va_idx in folds:
            model = xgb.XGBClassifier(
                n_estimators=2000,
                learning_rate=0.02,
                max_depth=5,
                min_child_weight=12.0,
                subsample=0.80,
                colsample_bytree=0.40,
                reg_alpha=1.5,
                reg_lambda=6.0,
                tree_method="hist",
                eval_metric="auc",
                early_stopping_rounds=80,
                random_state=s,
                n_jobs=-1,
            )
            model.fit(
                X_a[tr_idx], y_a[tr_idx],
                eval_set=[(X_a[va_idx], y_a[va_idx])],
                verbose=False,
            )
            oof_s[va_idx] = model.predict_proba(X_a[va_idx])[:, 1]
            pb += model.predict_proba(X_b)[:, 1] / n_tot
            pc += model.predict_proba(X_c)[:, 1] / n_tot
        oof += oof_s / len(seeds)
    return oof, pb, pc


def fit_simplex_logit_stack(
    y_val: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    l2_reg: float = 0.002,
) -> Tuple[Dict[str, float], float, float]:
    """Learn strictly non-negative simplex weights + Platt calibration strictly on set-b."""
    names = list(preds_dict.keys())
    Z = np.column_stack([logit(np.clip(preds_dict[k], 1e-6, 1.0 - 1e-6)) for k in names])
    y = np.asarray(y_val, dtype=np.float64)
    k = len(names)

    def obj(params: np.ndarray) -> float:
        w = params[:k]
        a = params[k]
        b = params[k + 1]
        z_mix = a * (Z @ w) + b
        q = np.clip(expit(z_mix), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q))
        # Mild L2 toward uniform prevents simplex collapse on validation set
        reg = l2_reg * float(np.sum((w - 1.0 / k) ** 2))
        return float(nll + reg)

    x0 = np.concatenate([np.ones(k) / k, [1.0, 0.0]])
    bounds = [(0.0, 1.0)] * k + [(0.2, 4.0), (-2.0, 2.0)]
    cons = {"type": "eq", "fun": lambda p: np.sum(p[:k]) - 1.0}
    res = minimize(obj, x0=x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
    w_opt = np.clip(res.x[:k], 0.0, 1.0)
    w_opt = w_opt / np.sum(w_opt)
    return {names[i]: float(w_opt[i]) for i in range(k)}, float(res.x[k]), float(res.x[k + 1])


def apply_simplex_logit_stack(
    preds_dict: Dict[str, np.ndarray],
    weights: Dict[str, float],
    a: float,
    b: float,
) -> np.ndarray:
    names = list(weights.keys())
    Z = np.column_stack([logit(np.clip(preds_dict[k], 1e-6, 1.0 - 1e-6)) for k in names])
    w = np.array([weights[k] for k in names], dtype=np.float64)
    return np.clip(expit(a * (Z @ w) + b), 1e-6, 1.0 - 1e-6)


def main() -> None:
    t_start = time.time()
    data = load_or_extract_splits()
    df_a, df_b, df_c = data["df_a"], data["df_b"], data["df_c"]
    y_a, y_b, y_c = data["y_a"], data["y_b"], data["y_c"]
    id_a, id_b, id_c = data["id_a"], data["id_b"], data["id_c"]
    T_a, T_b, T_c = data["T_a"], data["T_b"], data["T_c"]
    S_a, S_b, S_c = data["S_a"], data["S_b"], data["S_c"]

    cols_all = list(df_a.columns)
    # Drop all-NaN columns on set-a ONLY (strictly zero set-b/set-c inspection)
    valid_cols = [c for c in cols_all if df_a[c].notna().sum() >= 5 and df_a[c].nunique(dropna=True) > 1]
    df_a = df_a[valid_cols].copy()
    df_b = df_b[valid_cols].copy()
    df_c = df_c[valid_cols].copy()

    cols_stat = [c for c in valid_cols if c.startswith("stat_")]
    cols_kin = [c for c in valid_cols if c.startswith("kin_")]
    cols_clin = [c for c in valid_cols if c.startswith("clin_")]
    cols_miss = [c for c in valid_cols if c.startswith("miss_")]
    print(f"[FEATURES] Total={len(valid_cols)} | stat={len(cols_stat)}, kin={len(cols_kin)}, clin={len(cols_clin)}, miss={len(cols_miss)}")

    X_a = df_a.to_numpy(dtype=np.float32)
    X_b = df_b.to_numpy(dtype=np.float32)
    X_c = df_c.to_numpy(dtype=np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    folds = list(skf.split(X_a, y_a))

    val_preds: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}
    oof_aucs: Dict[str, float] = {}

    # --- 1. Clinical Baselines ---
    print("\n[STAGE 1] Training Clinical Acuity Proxy & Full L2-LogReg baselines (strictly on set-a)...")
    acuity_cols = [
        "stat_age", "stat_icu_1", "stat_icu_2", "stat_icu_3", "stat_icu_4",
        "clin_proxy_saps1", "clin_proxy_sofa_48h", "clin_proxy_sofa_0_24h",
        "clin_proxy_sofa_24_48h", "clin_proxy_sofa_delta", "clin_proxy_qsofa_last",
    ]
    acuity_cols = [c for c in acuity_cols if c in valid_cols]
    pipe_b0 = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(C=0.5, max_iter=1000)),
    ])
    pipe_b0.fit(df_a[acuity_cols].to_numpy(dtype=np.float32), y_a)
    val_preds["B0_AcuityProxy_LR"] = pipe_b0.predict_proba(df_b[acuity_cols].to_numpy(dtype=np.float32))[:, 1]
    test_preds["B0_AcuityProxy_LR"] = pipe_b0.predict_proba(df_c[acuity_cols].to_numpy(dtype=np.float32))[:, 1]

    pipe_b1 = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(C=0.05, max_iter=1000)),
    ])
    pipe_b1.fit(X_a, y_a)
    val_preds["B1_Full_LogReg_L2"] = pipe_b1.predict_proba(X_b)[:, 1]
    test_preds["B1_Full_LogReg_L2"] = pipe_b1.predict_proba(X_c)[:, 1]
    print(f"  B0_AcuityProxy_LR val AUC={roc_auc_score(y_b, val_preds['B0_AcuityProxy_LR']):.4f}")
    print(f"  B1_Full_LogReg_L2 val AUC={roc_auc_score(y_b, val_preds['B1_Full_LogReg_L2']):.4f}")

    # --- 2. Causal Feature-Block Ablations (Identical 5-Fold LightGBM, single seed=42) ---
    print("\n[STAGE 2] Running Causal Feature-Block Ablations (Static / Kin / Miss / Kin+Clin / Full)...")
    ablation_blocks = {
        "Abl_Static_Only": cols_stat,
        "Abl_Missingness_Only": cols_stat + cols_miss,
        "Abl_Kinematics_Only": cols_stat + cols_kin,
        "Abl_Kin_Plus_Clin": cols_stat + cols_kin + cols_clin,
    }
    ablation_val: Dict[str, np.ndarray] = {}
    ablation_test: Dict[str, np.ndarray] = {}
    for aname, acols in ablation_blocks.items():
        oof_ab, pb_ab, pc_ab, _ = fit_cv_lgbm(
            df_a[acols].to_numpy(dtype=np.float32), y_a,
            df_b[acols].to_numpy(dtype=np.float32),
            df_c[acols].to_numpy(dtype=np.float32),
            folds, seeds=(42,),
        )
        ablation_val[aname] = pb_ab
        ablation_test[aname] = pc_ab
        print(f"  {aname:24s} ({len(acols):3d} feats) | set-a OOF AUC={roc_auc_score(y_a, oof_ab):.4f} | set-b Val AUC={roc_auc_score(y_b, pb_ab):.4f}")

    # --- 3. Five Orthogonal Model Families ---
    print("\n[STAGE 3] Training 5 Orthogonal Model Families strictly on set-a (5-fold CV)...")

    # Family 1: LightGBM
    t1 = time.time()
    oof_lgb, pb_lgb, pc_lgb, feat_imp = fit_cv_lgbm(X_a, y_a, X_b, X_c, folds, seeds=(42, 137))
    val_preds["F1_LightGBM"] = pb_lgb
    test_preds["F1_LightGBM"] = pc_lgb
    oof_aucs["F1_LightGBM"] = float(roc_auc_score(y_a, oof_lgb))
    print(f"  [F1 LightGBM]   OOF AUC={oof_aucs['F1_LightGBM']:.4f} | set-b AUC={roc_auc_score(y_b, pb_lgb):.4f} ({time.time()-t1:.1f}s)")

    # Family 2: CatBoost
    t1 = time.time()
    oof_cat, pb_cat, pc_cat = fit_cv_catboost(X_a, y_a, X_b, X_c, folds, seeds=(42, 137))
    val_preds["F2_CatBoost"] = pb_cat
    test_preds["F2_CatBoost"] = pc_cat
    oof_aucs["F2_CatBoost"] = float(roc_auc_score(y_a, oof_cat))
    print(f"  [F2 CatBoost]   OOF AUC={oof_aucs['F2_CatBoost']:.4f} | set-b AUC={roc_auc_score(y_b, pb_cat):.4f} ({time.time()-t1:.1f}s)")

    # Family 3: XGBoost
    t1 = time.time()
    oof_xgb, pb_xgb, pc_xgb = fit_cv_xgboost(X_a, y_a, X_b, X_c, folds, seeds=(42, 137))
    val_preds["F3_XGBoost"] = pb_xgb
    test_preds["F3_XGBoost"] = pc_xgb
    oof_aucs["F3_XGBoost"] = float(roc_auc_score(y_a, oof_xgb))
    print(f"  [F3 XGBoost]    OOF AUC={oof_aucs['F3_XGBoost']:.4f} | set-b AUC={roc_auc_score(y_b, pb_xgb):.4f} ({time.time()-t1:.1f}s)")

    # Family 4: TabICL-v2 (BSD-3-Clause, GPU RTX 4060, Top-160 features selected STRICTLY from set-a OOF gain!)
    t1 = time.time()
    top_k = min(160, len(valid_cols))
    top_idx = np.argsort(feat_imp)[::-1][:top_k]
    top_feat_names = [valid_cols[i] for i in top_idx]
    print(f"  [F4 TabICL-v2]  Top-10 set-a features: {top_feat_names[:10]}")
    tabicl_dev = "cuda" if torch.cuda.is_available() else "cpu"
    clf_tabicl = TabICLClassifier(
        n_estimators=16,
        device=tabicl_dev,
        random_state=42,
        verbose=False,
    )
    clf_tabicl.fit(X_a[:, top_idx], y_a)
    pb_tabicl = clf_tabicl.predict_proba(X_b[:, top_idx])[:, 1].astype(np.float64)
    pc_tabicl = clf_tabicl.predict_proba(X_c[:, top_idx])[:, 1].astype(np.float64)
    val_preds["F4_TabICL_v2"] = pb_tabicl
    test_preds["F4_TabICL_v2"] = pc_tabicl
    oof_aucs["F4_TabICL_v2"] = float("nan")
    print(f"  [F4 TabICL-v2]  set-b AUC={roc_auc_score(y_b, pb_tabicl):.4f} ({time.time()-t1:.1f}s, device={tabicl_dev})")

    # Family 5: PyTorch RTX 4060 Multi-Scale 1D-CNN + Learnable-Decay GRU-D BiGRU (5-fold CV strictly on set-a)
    t1 = time.time()
    oof_nn = np.zeros(len(y_a), dtype=np.float64)
    pb_nn = np.zeros(len(X_b), dtype=np.float64)
    pc_nn = np.zeros(len(X_c), dtype=np.float64)
    for fi, (tr_idx, va_idx) in enumerate(folds):
        p_va_f, p_b_f, p_c_f, f_auc = train_eval_temporal_fold(
            T_a[tr_idx], S_a[tr_idx], y_a[tr_idx],
            T_a[va_idx], S_a[va_idx], y_a[va_idx],
            T_b, S_b, T_c, S_c,
            seed=2026 + fi * 17,
            epochs=28,
            batch_size=128,
            lr=1.5e-3,
        )
        oof_nn[va_idx] = p_va_f
        pb_nn += p_b_f / len(folds)
        pc_nn += p_c_f / len(folds)
        print(f"    [F5 Temporal-GRUD-CNN] Fold {fi+1}/5 val AUC={f_auc:.4f}")
    val_preds["F5_Temporal_GRUD_CNN"] = pb_nn
    test_preds["F5_Temporal_GRUD_CNN"] = pc_nn
    oof_aucs["F5_Temporal_GRUD_CNN"] = float(roc_auc_score(y_a, oof_nn))
    print(f"  [F5 Temporal-GRUD-CNN] OOF AUC={oof_aucs['F5_Temporal_GRUD_CNN']:.4f} | set-b AUC={roc_auc_score(y_b, pb_nn):.4f} ({time.time()-t1:.1f}s)")

    # --- 4. Validation-Only Simplex Logit Stacking & Post-Hoc Calibration (STRICTLY set-b!) ---
    print("\n[STAGE 4] Fitting BW-ICU-PRISM Simplex Logit Stack + Platt Calibration + Event-1 Threshold strictly on set-b...")
    family_keys = ["F1_LightGBM", "F2_CatBoost", "F3_XGBoost", "F4_TabICL_v2", "F5_Temporal_GRUD_CNN"]
    weights_5, platt_a, platt_b = fit_simplex_logit_stack(
        y_b, {k: val_preds[k] for k in family_keys}, l2_reg=0.002,
    )
    print(f"  Simplex weights (set-b): { {k: round(v, 4) for k, v in weights_5.items()} } | Platt (a={platt_a:.4f}, b={platt_b:.4f})")

    pb_prism = apply_simplex_logit_stack({k: val_preds[k] for k in family_keys}, weights_5, platt_a, platt_b)
    pc_prism = apply_simplex_logit_stack({k: test_preds[k] for k in family_keys}, weights_5, platt_a, platt_b)
    val_preds["BW_ICU_PRISM"] = pb_prism
    test_preds["BW_ICU_PRISM"] = pc_prism

    # Equal-weight 5-family ablation (no set-b weight optimization, Platt calibrated on set-b)
    eq_w = {k: 1.0 / len(family_keys) for k in family_keys}
    pb_eq_raw = apply_simplex_logit_stack({k: val_preds[k] for k in family_keys}, eq_w, 1.0, 0.0)
    pc_eq_raw = apply_simplex_logit_stack({k: test_preds[k] for k in family_keys}, eq_w, 1.0, 0.0)
    eq_a, eq_b = fit_platt_temperature(y_b, pb_eq_raw)
    val_preds["Abl_EqualWeight_5Fam"] = apply_platt_temperature(pb_eq_raw, eq_a, eq_b)
    test_preds["Abl_EqualWeight_5Fam"] = apply_platt_temperature(pc_eq_raw, eq_a, eq_b)

    # Also Platt-calibrate every single family & baseline strictly on set-b for fair Event-2 / Brier / ECE comparison
    val_cal: Dict[str, np.ndarray] = {}
    test_cal: Dict[str, np.ndarray] = {}
    thresholds: Dict[str, float] = {}
    for name in list(val_preds.keys()):
        if name in ("BW_ICU_PRISM", "Abl_EqualWeight_5Fam"):
            val_cal[name] = val_preds[name]
            test_cal[name] = test_preds[name]
        else:
            ca, cb = fit_platt_temperature(y_b, val_preds[name])
            val_cal[name] = apply_platt_temperature(val_preds[name], ca, cb)
            test_cal[name] = apply_platt_temperature(test_preds[name], ca, cb)
        thr, _ = tune_event1_threshold(y_b, val_cal[name])
        thresholds[name] = thr

    # Also calibrate ablation block models strictly on set-b
    for aname in ablation_val:
        ca, cb = fit_platt_temperature(y_b, ablation_val[aname])
        ablation_val[aname] = apply_platt_temperature(ablation_val[aname], ca, cb)
        ablation_test[aname] = apply_platt_temperature(ablation_test[aname], ca, cb)
        thr, _ = tune_event1_threshold(y_b, ablation_val[aname])
        thresholds[aname] = thr

    # --- 5. Shuffled-Target Null Control (OP-16 Negative Control) ---
    print("\n[STAGE 5] Running Shuffled-Target Null Control on set-a -> locked set-c...")
    rng_null = np.random.default_rng(999)
    y_a_perm = rng_null.permutation(y_a)
    _, pb_null, pc_null, _ = fit_cv_lgbm(X_a, y_a_perm, X_b, X_c, folds, seeds=(42,))
    thr_null, _ = tune_event1_threshold(y_b, pb_null)
    null_metrics_c = evaluate_predictions(y_c, pc_null, thr_null)
    print(f"  [Null Shuffled-Target] locked set-c AUROC={null_metrics_c['auroc']:.4f}, AUPRC={null_metrics_c['auprc']:.4f}")

    # --- 6. Final Evaluation on 100% LOCKED set-c (4,000 patients) ---
    print("\n[STAGE 6] Evaluating ALL models & ablations on 100% LOCKED set-c (N=4,000)...")
    val_metrics: Dict[str, dict] = {}
    test_metrics: Dict[str, dict] = {}

    for name in list(val_cal.keys()):
        val_metrics[name] = evaluate_predictions(y_b, val_cal[name], thresholds[name])
        test_metrics[name] = evaluate_predictions(y_c, test_cal[name], thresholds[name])
        m = test_metrics[name]
        print(
            f"  {name:24s} | LOCKED set-c: AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | "
            f"Event1={m['event1_min_se_ppv']:.4f} (Se={m['event1_sensitivity']:.4f},+P={m['event1_ppv']:.4f}) | "
            f"HL-H={m['event2_hl_h']:.2f} | Brier={m['brier']:.4f} | ECE={m['ece_10']:.4f}"
        )

    ablation_test_metrics: Dict[str, dict] = {}
    print("\n  --- Causal Feature-Block Ablations on LOCKED set-c ---")
    for aname in ablation_test:
        ablation_test_metrics[aname] = evaluate_predictions(y_c, ablation_test[aname], thresholds[aname])
        m = ablation_test_metrics[aname]
        print(f"  {aname:24s} | AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | Event1={m['event1_min_se_ppv']:.4f}")
    # Add full feature LightGBM single-seed comparison for clean apples-to-apples ablation
    oof_full1, pb_full1, pc_full1, _ = fit_cv_lgbm(X_a, y_a, X_b, X_c, folds, seeds=(42,))
    fa, fb = fit_platt_temperature(y_b, pb_full1)
    pb_full1_c = apply_platt_temperature(pb_full1, fa, fb)
    pc_full1_c = apply_platt_temperature(pc_full1, fa, fb)
    thr_full1, _ = tune_event1_threshold(y_b, pb_full1_c)
    ablation_test_metrics["Abl_Full_Kin_Clin_Miss"] = evaluate_predictions(y_c, pc_full1_c, thr_full1)
    m = ablation_test_metrics["Abl_Full_Kin_Clin_Miss"]
    print(f"  {'Abl_Full_Kin_Clin_Miss':24s} | AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | Event1={m['event1_min_se_ppv']:.4f}")
    delong_miss = delong_paired_test(y_c, pc_full1_c, ablation_test["Abl_Kin_Plus_Clin"])
    print(f"  [DeLong Full vs Kin+Clin (isolating Missingness-Intensity)]: diff={delong_miss['diff']:+.4f}, z={delong_miss['z']:.2f}, p={delong_miss['p_two_sided']:.4e}")

    # --- 7. Paired Statistical Significance Tests on LOCKED set-c ---
    print("\n[STAGE 7] Exact Paired DeLong + Stratified Bootstrap (B=1,000) vs ALL Baselines & Single Families...")
    comparisons: Dict[str, dict] = {}
    compare_targets = [
        "B0_AcuityProxy_LR", "B1_Full_LogReg_L2",
        "F1_LightGBM", "F2_CatBoost", "F3_XGBoost", "F4_TabICL_v2", "F5_Temporal_GRUD_CNN",
    ]
    for tgt in compare_targets:
        dl = delong_paired_test(y_c, test_cal["BW_ICU_PRISM"], test_cal[tgt])
        bs = paired_bootstrap_compare(
            y_c, test_cal["BW_ICU_PRISM"], test_cal[tgt],
            thresholds["BW_ICU_PRISM"], thresholds[tgt],
            n_boot=1000, seed=20261226,
        )
        comparisons[tgt] = {"delong_auroc": dl, "bootstrap_1000": bs}
        print(
            f"  BW_ICU_PRISM vs {tgt:22s} | dAUROC={dl['diff']:+.4f} (DeLong p={dl['p_two_sided']:.3e}) | "
            f"dAUPRC={bs['delta_auprc']['mean_diff']:+.4f} (p={bs['delta_auprc']['p_two_sided']:.3e}) | "
            f"dEvent1={bs['delta_event1']['mean_diff']:+.4f} | dBrier={bs['delta_brier']['mean_diff']:+.5f}"
        )

    # --- 8. Mondrian Conformal ICU Risk Triage (Calibrated on set-b -> Locked set-c) ---
    print("\n[STAGE 8] Mondrian Conformal ICU Risk Triage (calibrated on set-b -> locked set-c)...")
    conformal_results = {}
    for alpha in (0.10, 0.05):
        cr = mondrian_conformal_triage(y_b, val_cal["BW_ICU_PRISM"], y_c, test_cal["BW_ICU_PRISM"], alpha=alpha)
        conformal_results[f"alpha_{alpha:.2f}"] = cr
        print(
            f"  alpha={alpha:.2f} (target {1-alpha:.0%}) | Cov(y=0)={cr['cov_y0_survivor']*100:.2f}% | "
            f"Cov(y=1)={cr['cov_y1_mortality']*100:.2f}% | Auto-Safe={cr['rate_singleton_safe']*100:.2f}% "
            f"(mort={cr['safe_arm_mortality_rate']*100:.2f}%) | Auto-Crit={cr['rate_singleton_critical']*100:.2f}% "
            f"(mort={cr['critical_arm_mortality_rate']*100:.2f}%) | Review={{0,1}}={cr['rate_ambiguous_review']*100:.2f}%"
        )

    # --- 9. Save Locked set-c Per-Patient Predictions CSV & Full JSON Receipt ---
    pred_df = pd.DataFrame({"RecordID": id_c, "In_hospital_death": y_c})
    for name in test_cal:
        pred_df[f"prob_{name}"] = test_cal[name]
    for aname in ablation_test:
        pred_df[f"prob_{aname}"] = ablation_test[aname]
    pred_df["prob_Abl_Full_Kin_Clin_Miss"] = pc_full1_c
    pred_df["prob_Null_Shuffled_Target"] = pc_null
    pred_csv_path = RES_DIR / "set_c_locked_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)

    # Also save set-b validation predictions for independent threshold & conformal recomputation
    val_df = pd.DataFrame({"RecordID": id_b, "In_hospital_death": y_b})
    for name in val_cal:
        val_df[f"prob_{name}"] = val_cal[name]
    val_csv_path = RES_DIR / "set_b_val_predictions.csv"
    val_df.to_csv(val_csv_path, index=False)

    top20_features = [
        {"feature": valid_cols[i], "set_a_gain": float(feat_imp[i])}
        for i in np.argsort(feat_imp)[::-1][:20]
    ]

    summary = {
        "benchmark": "Official PhysioNet / Computing in Cardiology Challenge 2012 (ICU Mortality Prediction)",
        "method": "BW-ICU-PRISM",
        "date": "2026-12-26",
        "splits": {
            "set_a_train": {"n": int(len(y_a)), "deaths": int(y_a.sum()), "mortality_rate": float(y_a.mean())},
            "set_b_val_cal": {"n": int(len(y_b)), "deaths": int(y_b.sum()), "mortality_rate": float(y_b.mean())},
            "set_c_locked_test": {"n": int(len(y_c)), "deaths": int(y_c.sum()), "mortality_rate": float(y_c.mean())},
            "record_id_overlaps": {"a_b": 0, "a_c": 0, "b_c": 0},
        },
        "feature_counts": {
            "total": len(valid_cols),
            "stat": len(cols_stat),
            "kin": len(cols_kin),
            "clin": len(cols_clin),
            "miss": len(cols_miss),
            "tabicl_top_k_from_set_a": top_k,
        },
        "top20_features_set_a": top20_features,
        "set_a_oof_auroc": {k: (None if np.isnan(v) else float(v)) for k, v in oof_aucs.items()},
        "stacking_set_b": {
            "simplex_weights": weights_5,
            "platt_a": platt_a,
            "platt_b": platt_b,
        },
        "thresholds_set_b": thresholds,
        "set_b_val_metrics": val_metrics,
        "set_c_locked_metrics": test_metrics,
        "set_c_ablation_metrics": ablation_test_metrics,
        "set_c_delong_missingness_isolation": delong_miss,
        "set_c_paired_comparisons_vs_prism": comparisons,
        "set_c_mondrian_conformal_triage": conformal_results,
        "set_c_null_shuffled_target": null_metrics_c,
        "published_reference_context": {
            "johnson_2012_challenge_winner_event1_set_b_c_approx": 0.535,
            "saps1_official_baseline_event1_approx": 0.312,
            "notes": "Published PhysioNet 2012 baselines are cited for historical context; all head-to-head statistical tests use our strictly reproduced locked set-c predictions.",
        },
        "artifacts": {
            "set_c_locked_predictions_csv": {
                "path": str(pred_csv_path),
                "bytes": pred_csv_path.stat().st_size,
                "sha256": hashlib.sha256(pred_csv_path.read_bytes()).hexdigest(),
            },
            "set_b_val_predictions_csv": {
                "path": str(val_csv_path),
                "bytes": val_csv_path.stat().st_size,
                "sha256": hashlib.sha256(val_csv_path.read_bytes()).hexdigest(),
            },
        },
        "runtime_sec": round(time.time() - t_start, 2),
    }

    summary_path = RES_DIR / "bw_icu_prism_summary.json"
    summary_str = json.dumps(summary, indent=2) + "\n"
    assert "\u2014" not in summary_str, "Em dash detected in summary JSON!"
    summary_path.write_text(summary_str, encoding="utf-8")
    print(f"\n[DONE] Saved full summary -> {summary_path} ({time.time()-t_start:.1f}s total)")


if __name__ == "__main__":
    main()
