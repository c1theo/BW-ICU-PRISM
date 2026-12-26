"""Generate crisp 300-DPI 4-panel clinical publication dashboard for BW-ICU-PRISM
on Official PhysioNet / Computing in Cardiology Challenge 2012 (Locked set-c, N=4,000).
Zero em dashes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def build_dashboard() -> Path:
    summary = json.loads((RES_DIR / "bw_icu_prism_summary.json").read_text(encoding="utf-8"))
    df_c = pd.read_csv(RES_DIR / "set_c_locked_predictions.csv")
    y_c = df_c["In_hospital_death"].to_numpy(dtype=np.float64)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: Locked set-c AUROC & AUPRC across Baselines, 5 Families & BW-ICU-PRISM ---
    ax = axes[0, 0]
    m_c = summary["set_c_locked_metrics"]
    order = [
        ("B0_AcuityProxy_LR", "Acuity Proxy LR"),
        ("B1_Full_LogReg_L2", "Full L2 LogReg"),
        ("F5_Temporal_GRUD_CNN", "Temporal GRU-D+CNN"),
        ("F3_XGBoost", "XGBoost (5-Fold)"),
        ("F1_LightGBM", "LightGBM (5-Fold)"),
        ("F2_CatBoost", "CatBoost (5-Fold)"),
        ("F4_TabICL_v2", "TabICL-v2 (BSD-3)"),
        ("BW_ICU_PRISM", "BW-ICU-PRISM (5-Fam)"),
    ]
    labels = [lbl for _, lbl in order]
    aurocs = [m_c[k]["auroc"] for k, _ in order]
    auprcs = [m_c[k]["auprc"] for k, _ in order]
    y_pos = np.arange(len(order))
    h = 0.36

    cols_auc = ["#94A3B8", "#94A3B8", "#3B82F6", "#3B82F6", "#3B82F6", "#3B82F6", "#6366F1", "#059669"]
    cols_prc = ["#CBD5E1", "#CBD5E1", "#93C5FD", "#93C5FD", "#93C5FD", "#93C5FD", "#A5B4FC", "#34D399"]

    bars1 = ax.barh(y_pos + h / 2, aurocs, height=h, color=cols_auc, label="AUROC", edgecolor="none")
    bars2 = ax.barh(y_pos - h / 2, auprcs, height=h, color=cols_prc, label="AUPRC", edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlim(0.30, 0.96)
    ax.set_xlabel("Score on 100% Locked set-c (N = 4,000 ICU Stays)")
    ax.set_title("A. Locked set-c Discrimination: 5 Orthogonal Families vs BW-ICU-PRISM")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars1, aurocs):
        ax.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color="#0F172A")
    for b, v in zip(bars2, auprcs):
        ax.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=7.0, color="#334155")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)

    # --- Panel B: Causal Feature-Block Ablation on Locked set-c ---
    ax = axes[0, 1]
    abl = summary["set_c_ablation_metrics"]
    abl_order = [
        ("Abl_Static_Only", "Static\nContext"),
        ("Abl_Missingness_Only", "Static +\nMissingness"),
        ("Abl_Kinematics_Only", "Static +\nKinematics"),
        ("Abl_Kin_Plus_Clin", "Kinematics +\nClinical"),
        ("Abl_Full_Kin_Clin_Miss", "Full (Kin+Clin\n+Missingness)"),
        ("BW_ICU_PRISM", "BW-ICU-PRISM\n(5-Family Stack)"),
    ]
    x_pos = np.arange(len(abl_order))
    abl_auc = [m_c["BW_ICU_PRISM"]["auroc"] if k == "BW_ICU_PRISM" else abl[k]["auroc"] for k, _ in abl_order]
    abl_e1 = [m_c["BW_ICU_PRISM"]["event1_min_se_ppv"] if k == "BW_ICU_PRISM" else abl[k]["event1_min_se_ppv"] for k, _ in abl_order]
    w = 0.36
    b_a = ax.bar(x_pos - w / 2, abl_auc, width=w, color=["#94A3B8", "#64748B", "#3B82F6", "#2563EB", "#1D4ED8", "#059669"], label="AUROC")
    b_e = ax.bar(x_pos + w / 2, abl_e1, width=w, color=["#CBD5E1", "#94A3B8", "#93C5FD", "#60A5FA", "#3B82F6", "#34D399"], label="Event-1 min(Se, +P)")
    ax.axhline(0.535, color="#DC2626", linestyle=":", linewidth=1.2, label="2012 Winner Ref (~0.535 Event-1)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in abl_order], fontsize=7.6)
    ax.set_ylim(0.20, 1.05)
    ax.set_ylabel("Locked set-c Metric")
    ax.set_title("B. Causal Feature-Block & Multi-Family Stacking Ablations")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(b_a, abl_auc):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")
    for b, v in zip(b_e, abl_e1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=6.9, color="#334155")
    dl_m = summary["set_c_delong_missingness_isolation"]
    ax.text(
        0.02, 0.94,
        f"Missingness-Intensity lift over Kin+Clin: {dl_m['diff']:+.4f} AUROC (DeLong p={dl_m['p_two_sided']:.2e})",
        transform=ax.transAxes, fontsize=7.3, bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.90), ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.8)

    # --- Panel C: Event-2 Risk Decile Calibration Curve on Locked set-c ---
    ax = axes[1, 0]
    for col, lbl, clr, mk in (
        ("prob_BW_ICU_PRISM", f"BW-ICU-PRISM (HL-H={m_c['BW_ICU_PRISM']['event2_hl_h']:.2f}, ECE={m_c['BW_ICU_PRISM']['ece_10']:.4f})", "#059669", "o"),
        ("prob_F4_TabICL_v2", f"TabICL-v2 (HL-H={m_c['F4_TabICL_v2']['event2_hl_h']:.2f}, ECE={m_c['F4_TabICL_v2']['ece_10']:.4f})", "#6366F1", "s"),
        ("prob_B0_AcuityProxy_LR", f"Acuity Proxy LR (HL-H={m_c['B0_AcuityProxy_LR']['event2_hl_h']:.2f}, ECE={m_c['B0_AcuityProxy_LR']['ece_10']:.4f})", "#94A3B8", "^"),
    ):
        p = df_c[col].to_numpy(dtype=np.float64)
        order_idx = np.argsort(p)
        ys = np.array_split(y_c[order_idx], 10)
        ps = np.array_split(p[order_idx], 10)
        mean_p = [float(x.mean()) for x in ps]
        mean_y = [float(x.mean()) for x in ys]
        ax.plot(mean_p, mean_y, marker=mk, linewidth=1.8, markersize=5.2, color=clr, label=lbl)
    ax.plot([0, 0.72], [0, 0.72], linestyle="--", color="#334155", linewidth=1.0, label="Perfect Calibration")
    ax.set_xlim(-0.01, 0.72)
    ax.set_ylim(-0.01, 0.72)
    ax.set_xlabel("Mean Predicted Mortality Probability (10 Risk Deciles)")
    ax.set_ylabel("Observed Mortality Rate on Locked set-c")
    ax.set_title("C. Official Event-2 Risk-Decile Calibration (Platt Fit Strictly on set-b)")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3)

    # --- Panel D: Mondrian Conformal ICU Risk Triage on Locked set-c ---
    ax = axes[1, 1]
    conf = summary["set_c_mondrian_conformal_triage"]
    c90 = conf["alpha_0.10"]
    c95 = conf["alpha_0.05"]
    triage_labels = [
        f"90% Target\nCov(y=0)={c90['cov_y0_survivor']*100:.1f}%\nCov(y=1)={c90['cov_y1_mortality']*100:.1f}%",
        f"95% Target\nCov(y=0)={c95['cov_y0_survivor']*100:.1f}%\nCov(y=1)={c95['cov_y1_mortality']*100:.1f}%",
    ]
    safe = np.array([c90["rate_singleton_safe"], c95["rate_singleton_safe"]]) * 100.0
    ambig = np.array([c90["rate_ambiguous_review"], c95["rate_ambiguous_review"]]) * 100.0
    crit = np.array([c90["rate_singleton_critical"], c95["rate_singleton_critical"]]) * 100.0
    x_t = np.arange(2)
    bw = 0.48
    ax.bar(x_t, safe, width=bw, color="#10B981", label="Auto-Cleared Safe {0}")
    ax.bar(x_t, ambig, width=bw, bottom=safe, color="#F59E0B", label="Clinician Review {0, 1}")
    ax.bar(x_t, crit, width=bw, bottom=safe + ambig, color="#EF4444", label="Immediate ICU Escalation {1}")

    for idx, cr in enumerate((c90, c95)):
        s_v, a_v, c_v = safe[idx], ambig[idx], crit[idx]
        if s_v > 6:
            ax.text(idx, s_v / 2, f"{s_v:.1f}%\n(mort {cr['safe_arm_mortality_rate']*100:.1f}%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")
        if a_v > 6:
            ax.text(idx, s_v + a_v / 2, f"{a_v:.1f}%\nReview", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A")
        if c_v > 4:
            ax.text(idx, s_v + a_v + c_v / 2, f"{c_v:.1f}% (mort {cr['critical_arm_mortality_rate']*100:.0f}%)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="white")
        else:
            ax.text(idx, 101.5, f"Crit {c_v:.1f}% (mort {cr['critical_arm_mortality_rate']*100:.0f}%)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#B91C1C")

    ax.set_xticks(x_t)
    ax.set_xticklabels(triage_labels, fontsize=8.0)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Share of Locked set-c ICU Patients (%)")
    ax.set_title("D. Mondrian Conformal ICU Risk Triage (Calibrated on set-b -> set-c)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.1, ncol=3)

    fig.suptitle(
        "BespokeWorks BW-ICU-PRISM: Official PhysioNet Challenge 2012 (12,000 ICU Stays | Locked set-c N = 4,000)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = RES_DIR / "fig1_bw_icu_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {out_path} ({out_path.stat().st_size:,} B)")
    return out_path


if __name__ == "__main__":
    build_dashboard()
