"""Stage 7: Publication-quality figures (300 DPI PNG + vector PDF) and CSV/LaTeX summary tables.

Reads saved JSON reports from:
  - results/gate1_root_zone/gate1_report.json
  - results/gate2_coverage/gate2_report.json
  - results/metrics/main_loso_summary.json & main_loso_folds.json
  - results/metrics/exp2_root_zone.json
  - results/metrics/ablations_loso.json
  - results/metrics/manzano_external.json
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import load_config


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "navy": "#1E3A5F",
    "teal": "#0E7C7B",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#64748B",
    "green": "#15803D",
    "purple": "#6D28D9",
    "sky": "#0284C7",
}

SHORT_LABELS = {
    "Logged_Threshold": "Logged\nThreshold",
    "FAO56_ET": "FAO-56\nET Rule",
    "Behavior_Cloning": "Behavior\nCloning",
    "Offline_DQN": "Offline DQN\n(α=0)",
    "Offline_DQN+Safety": "DQN +\nSafety",
    "Discrete_BCQ": "Discrete\nBCQ",
    "Discrete_IQL": "Discrete\nIQL",
    "Discrete_CQL": "Discrete\nCQL",
    "Discrete_CQL+Safety": "CQL +\nSafety",
}


def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.png / .pdf")


def fig1_gate1(cfg: dict, fig_dir: Path) -> None:
    res_dir = Path(cfg["paths"]["results_dir"])
    proc_dir = Path(cfg["paths"]["processed_dir"])
    g1 = json.loads((res_dir / "gate1_root_zone" / "gate1_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Manzano & Adamo S4 time series (observed vs open-loop vs nudged)
    ax = axes[0]
    df_m = pd.read_parquet(proc_dir / "manzano" / "manzano_with_rz.parquet")
    split_t = g1["manzano"]["split_t"]
    days = df_m["days_since_start"].to_numpy()
    obs = df_m["theta_obs_vwc"].to_numpy()
    op = df_m["theta1_open_vwc"].to_numpy()
    nu = df_m["theta1_vwc"].to_numpy()

    ax.plot(days, obs, ".", color="#334155", ms=1.8, alpha=0.55, label="Observed sensor (VWC eq.)")
    ax.plot(days, op, "-", color=PALETTE["crimson"], lw=1.4, label="Open-loop 3-layer model")
    ax.plot(days, nu, "-", color=PALETTE["teal"], lw=1.3, alpha=0.9, label="Sensor-nudged 3-layer model")
    ax.axvline(days[split_t], color=PALETTE["amber"], ls="--", lw=1.4, label="70/30 chronological split")
    ax.set_xlabel("Days since start (Manzano Strawberry, 2022)")
    ax.set_ylabel("Volumetric Water Content eq. (m³/m³)")
    ax.set_title("(a) Open-Loop Drift vs. Sensor-Nudged Tracking")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Gate 1 Validation RMSE across all 6 datasets
    ax = axes[1]
    labels = ["Adamo S1", "Adamo S2", "Adamo S3", "Adamo S4", "Adamo S5", "Manzano"]
    open_rmse = [g1["adamo"][str(z)]["metrics_val_open_reinit"]["rmse"] for z in range(1, 6)] + [g1["manzano"]["metrics_val_open_reinit"]["rmse"]]
    h24_rmse = [g1["adamo"][str(z)]["metrics_val_24h_open"]["rmse"] for z in range(1, 6)] + [g1["manzano"]["metrics_val_24h_open"]["rmse"]]
    nud_rmse = [g1["adamo"][str(z)]["metrics_val_nudged"]["rmse"] for z in range(1, 6)] + [g1["manzano"]["metrics_val_nudged"]["rmse"]]

    x = np.arange(len(labels))
    w = 0.26
    ax.bar(x - w, open_rmse, w, color=PALETTE["crimson"], alpha=0.85, label="30%-tail open-loop")
    ax.bar(x, h24_rmse, w, color=PALETTE["amber"], alpha=0.85, label="24h open-loop")
    ax.bar(x + w, nud_rmse, w, color=PALETTE["teal"], alpha=0.85, label="Sensor-nudged")
    ax.axhline(0.03, color=PALETTE["navy"], ls="--", lw=1.5, label="Gate 1 threshold (0.03)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Validation RMSE (m³/m³)")
    ax.set_ylim(0, min(0.23, max(open_rmse) * 1.15))
    ax.set_title("(b) Gate 1 Root-Zone Validation RMSE")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    save_fig(fig, fig_dir, "fig1_gate1_root_zone")


def fig2_gate2(cfg: dict, fig_dir: Path) -> None:
    res_dir = Path(cfg["paths"]["results_dir"])
    g2 = json.loads((res_dir / "gate2_coverage" / "gate2_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel A: Single-sector vs Pooled multi-action support (|A|=3)
    ax = axes[0]
    a3 = g2["adamo"]["n_actions_3"]
    names = ["S1", "S2", "S3", "S4", "S5", "Pooled\n(|A|=3)", "Pooled\n(|A|=2)", "Manzano\n(|A|=2)"]
    multi = [a3["per_sector"][str(z)]["multi_action_support_frac"] * 100 for z in range(1, 6)] + [
        a3["pooled"]["multi_action_support_frac"] * 100,
        g2["adamo"]["n_actions_2"]["pooled"]["multi_action_support_frac"] * 100,
        g2["manzano"]["n_actions_2"]["multi_action_support_frac"] * 100,
    ]
    colors = [PALETTE["slate"]] * 5 + [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"]]
    bars = ax.bar(np.arange(len(names)), multi, color=colors, alpha=0.9, edgecolor="white")
    for b, val in zip(bars, multi):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("States with ≥2 Supported Actions (%)")
    ax.set_ylim(0, max(multi) * 1.18)
    ax.set_title("(a) Action Support Coverage: Single vs. Pooled")

    # Panel B: Normalized entropy (overall vs active irrigation region) across |A|
    ax = axes[1]
    cats = ["Adamo |A|=4", "Adamo |A|=3", "Adamo |A|=2", "Manzano |A|=2"]
    h_all = [
        g2["adamo"]["n_actions_4"]["pooled"]["mean_norm_entropy"],
        g2["adamo"]["n_actions_3"]["pooled"]["mean_norm_entropy"],
        g2["adamo"]["n_actions_2"]["pooled"]["mean_norm_entropy"],
        g2["manzano"]["n_actions_2"]["mean_norm_entropy"],
    ]
    h_act = [
        g2["adamo"]["n_actions_4"]["pooled"]["active_region_norm_entropy"],
        g2["adamo"]["n_actions_3"]["pooled"]["active_region_norm_entropy"],
        g2["adamo"]["n_actions_2"]["pooled"]["active_region_norm_entropy"],
        g2["manzano"]["n_actions_2"]["active_region_norm_entropy"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, h_all, w, color=PALETTE["navy"], alpha=0.88, label="All states")
    ax.bar(x + w / 2, h_act, w, color=PALETTE["teal"], alpha=0.88, label="Active region (p(irr)>0.05)")
    for i in range(len(cats)):
        ax.text(x[i] - w / 2, h_all[i] + 0.015, f"{h_all[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i] + w / 2, h_act[i] + 0.015, f"{h_act[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Normalized Shannon Entropy H_norm")
    ax.set_ylim(0, 0.82)
    ax.set_title("(b) Behavior Policy Entropy Across Action Spaces")
    ax.legend(loc="upper right", frameon=True)

    save_fig(fig, fig_dir, "fig2_gate2_coverage")


def fig3_main_comparison(cfg: dict, fig_dir: Path) -> None:
    m_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    agg = json.loads((m_dir / "main_loso_summary.json").read_text(encoding="utf-8"))
    sm = agg["summary_methods"]

    order = [
        "Logged_Threshold",
        "FAO56_ET",
        "Behavior_Cloning",
        "Offline_DQN",
        "Offline_DQN+Safety",
        "Discrete_BCQ",
        "Discrete_IQL",
        "Discrete_CQL",
        "Discrete_CQL+Safety",
    ]
    labels = [SHORT_LABELS[m] for m in order]
    bar_colors = [
        PALETTE["slate"],
        PALETTE["sky"],
        "#6B7280",
        PALETTE["crimson"],
        "#F97316",
        PALETTE["purple"],
        PALETTE["amber"],
        PALETTE["navy"],
        PALETTE["teal"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    x = np.arange(len(order))

    # Panel A: Paired Improvement in FQE Return vs Logged Threshold (read directly from saved JSON!)
    ax = axes[0]
    d_means = [sm[m]["paired_delta_reward"]["mean"] for m in order]
    d_lo = [max(0.0, sm[m]["paired_delta_reward"]["mean"] - sm[m]["paired_delta_reward"]["ci95_lo"]) for m in order]
    d_hi = [max(0.0, sm[m]["paired_delta_reward"]["ci95_hi"] - sm[m]["paired_delta_reward"]["mean"]) for m in order]
    ax.bar(x, d_means, color=bar_colors, alpha=0.9, yerr=[d_lo, d_hi], capsize=3, error_kw={"lw": 1.0})
    ax.axhline(0.0, color=PALETTE["slate"], ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("\n", " ") for l in labels], rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Paired Δ FQE Return vs. Logged (higher = better)")
    ax.set_title("(a) Paired Return Gain vs. Logged (95% CI)")

    # Panel B: Water Saving (%) vs Delta Below MAD (pp)
    ax = axes[1]
    wsav = [sm[m]["water_saving_fqe_pct"]["mean"] for m in order]
    dmad = [sm[m]["delta_below_mad_pp"]["mean"] for m in order]
    offsets = {
        "Logged_Threshold": (6, 4),
        "FAO56_ET": (-68, 4),
        "Behavior_Cloning": (-58, -14),
        "Offline_DQN": (8, -2),
        "Offline_DQN+Safety": (8, -4),
        "Discrete_BCQ": (8, -2),
        "Discrete_IQL": (-58, -14),
        "Discrete_CQL": (-64, 5),
        "Discrete_CQL+Safety": (7, -11),
    }
    for i, m in enumerate(order):
        ax.scatter(dmad[i], wsav[i], s=95, color=bar_colors[i], edgecolor="black", lw=0.7, zorder=4)
        ox, oy = offsets.get(m, (5, 3))
        ax.annotate(SHORT_LABELS[m].replace("\n", " "), (dmad[i], wsav[i]),
                    xytext=(ox, oy), textcoords="offset points", fontsize=7.6)
    ax.axvline(0.0, color=PALETTE["slate"], ls=":", lw=1.0)
    ax.axvline(float(cfg["training"]["non_inferiority_delta_pct"]), color=PALETTE["crimson"], ls="--", lw=1.3, label="Safety margin δ=+2.0 pp")
    ax.axhline(0.0, color=PALETTE["slate"], ls=":", lw=1.0)
    # Dynamic axis limits so all points & labels are cleanly visible
    all_x = dmad + [0.0, float(cfg["training"]["non_inferiority_delta_pct"])]
    all_y = wsav + [0.0]
    ax.set_xlim(min(all_x) - 0.9, max(all_x) + 1.2)
    ax.set_ylim(min(all_y) - 45.0, max(all_y) + 55.0)
    ax.set_xlabel("Δ Hours Below MAD vs. Logged (percentage points)")
    ax.set_ylabel("FQE Water Saving vs. Logged (%)")
    ax.set_title("(b) Water Savings vs. Crop-Stress Safety")
    ax.legend(loc="lower right", frameon=True)

    # Panel C: OOD Action Rate (%)
    ax = axes[2]
    ood = [sm[m]["ood_action_rate"]["mean"] * 100.0 for m in order]
    ax.bar(x, ood, color=bar_colors, alpha=0.9)
    for i, v in enumerate(ood):
        ax.text(i, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("\n", " ") for l in labels], rotation=32, ha="right", fontsize=8)
    ax.set_ylim(0, max(ood) * 1.15)
    ax.set_ylabel("Out-of-Support Action Rate (%)")
    ax.set_title("(c) Distribution Shift: OOD Actions (π_β < 0.05)")

    save_fig(fig, fig_dir, "fig3_main_comparison")


def fig4_alpha_and_pareto(cfg: dict, fig_dir: Path) -> None:
    m_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    agg = json.loads((m_dir / "main_loso_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((m_dir / "ablations_loso.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: Exp 3a alpha sweep
    ax = axes[0]
    sw = agg["exp3a_alpha_sweep"]
    alphas = [0.0] + list(cfg["training"]["cql_alphas"])
    x = np.arange(len(alphas))
    ood = [sw[str(a)]["ood_action_rate"] * 100.0 for a in alphas]
    wsav = [sw[str(a)]["water_saving_fqe_pct"] for a in alphas]
    mad = [sw[str(a)]["fqe_below_mad_pct"] for a in alphas]

    l1 = ax.plot(x, wsav, "o-", color=PALETTE["teal"], lw=2.0, label="FQE Water Saving (%)")
    l2 = ax.plot(x, ood, "s--", color=PALETTE["crimson"], lw=1.8, label="OOD Action Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:g}" for a in alphas])
    ax.set_xlabel("CQL Conservatism Weight α (α = 0 is Offline DQN)")
    ax.set_ylabel("Water Saving / OOD Rate (%)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(x, mad, "^:", color=PALETTE["navy"], lw=1.8, label="Hours Below MAD (%)")
    ax2.set_ylabel("Hours Below MAD (%)", color=PALETTE["navy"])
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="best", frameon=True)
    ax.set_title("(a) Effect of CQL Conservatism α (Exp. 3a)")

    # Panel B: Pareto frontier w1/w3 (consistent per-fold mean water saving matching text!)
    ax = axes[1]
    ratios = list(cfg["mdp"]["pareto_w1_w3_ratios"])
    log_w_by_s = {r["sector"]: r["fqe_water_h"] for r in agg["per_fold_table"]["Logged_Threshold"]}
    p_mad, p_wsav = [], []
    for r in ratios:
        rs = str(r)
        m_v = float(np.mean([f["pareto_w1_w3"][rs]["fqe_below_mad_pct"] for f in abl]))
        w_sav_fold = [
            100.0 * (log_w_by_s[f["sector"]] - f["pareto_w1_w3"][rs]["fqe_water_h"]) / max(log_w_by_s[f["sector"]], 1e-6)
            for f in abl
        ]
        p_mad.append(m_v)
        p_wsav.append(float(np.mean(w_sav_fold)))

    ax.plot(p_mad, p_wsav, "o-", color=PALETTE["navy"], lw=2.0, ms=7)
    for r, xm, yw in zip(ratios, p_mad, p_wsav):
        ox = -38 if r == 1 else 6
        oy = -12 if r == 4 else 5
        ax.annotate(f"w₁/w₃={r:g}", (xm, yw), xytext=(ox, oy), textcoords="offset points", fontsize=8.5)
    log_mad = agg["summary_methods"]["Logged_Threshold"]["fqe_below_mad_pct"]["mean"]
    ax.scatter([log_mad], [0.0], color=PALETTE["crimson"], marker="D", s=80, zorder=5, label="Logged Threshold")
    ax.set_xlim(min(p_mad + [log_mad]) - 0.5, max(p_mad + [log_mad]) + 0.5)
    ax.set_ylim(min(p_wsav + [0.0]) - 5.0, max(p_wsav + [0.0]) + 6.0)
    ax.set_xlabel("FQE Hours Below MAD (%)")
    ax.set_ylabel("FQE Water Saving vs. Logged (%)")
    ax.set_title("(b) Safety–Savings Pareto Trade-off (w₁/w₃ Sweep)")
    ax.legend(loc="best", frameon=True)

    save_fig(fig, fig_dir, "fig4_alpha_and_pareto")


def fig5_exp2_and_transfer(cfg: dict, fig_dir: Path) -> None:
    m_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    agg = json.loads((m_dir / "main_loso_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((m_dir / "exp2_root_zone.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))

    # Panel A: Experiment 2 state/reward ablation
    ax = axes[0]
    vkeys = ["E2_A_SensorOnly", "E2_B_SensorLayers", "E2_C_SensorLayersDrainState", "E2_D_FullWithDrainPenalty"]
    vlabels = ["Sensor\nOnly", "+3-Layer\nState", "+Drainage\nState", "+Drainage\nPenalty"]
    drains = [np.mean([np.mean([r["fqe_drainage_mm_h"] for r in f["variants"][vk]]) for f in exp2]) for vk in vkeys]
    mads = [np.mean([np.mean([r["fqe_below_mad_pct"] for r in f["variants"][vk]]) for f in exp2]) for vk in vkeys]
    x = np.arange(len(vkeys))
    w = 0.35
    ax.bar(x - w / 2, [d * 100.0 for d in drains], w, color=PALETTE["sky"], label="Est. Drainage (×0.01 mm/h)")
    ax.bar(x + w / 2, mads, w, color=PALETTE["amber"], label="Hours Below MAD (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(vlabels)
    ax.set_ylim(0, 42)
    ax.set_ylabel("Value (mm/100h or %)")
    ax.set_title("(a) Exp. 2: Root-Zone State & Drainage Ablation")
    ax.legend(loc="upper center", ncol=2, frameon=True)

    # Panel B: Experiment 4 Leave-One-Sector-Out per-sector comparison
    ax = axes[1]
    pf_cql = agg["per_fold_table"]["Discrete_CQL"]
    pf_safe = agg["per_fold_table"]["Discrete_CQL+Safety"]
    pf_log = agg["per_fold_table"]["Logged_Threshold"]
    sectors = [f"S{r['sector']}\n({cfg['sites']['adamo']['sectors'][r['sector']]['label'].split()[0]})" for r in pf_log]
    x = np.arange(len(sectors))
    w = 0.27
    ax.bar(x - w, [r["fqe_reward_h"] for r in pf_log], w, color=PALETTE["slate"], label="Logged Threshold")
    ax.bar(x, [r["fqe_reward_h"] for r in pf_cql], w, color=PALETTE["navy"], label="Discrete CQL")
    ax.bar(x + w, [r["fqe_reward_h"] for r in pf_safe], w, color=PALETTE["teal"], label="CQL + Safety")
    ax.set_xticks(x)
    ax.set_xticklabels(sectors)
    ax.set_ylabel("Held-Out Sector FQE Return (higher = better)")
    ax.set_title("(b) Exp. 4: Leave-One-Sector-Out Cross-Crop Transfer")
    ax.legend(loc="lower left", frameon=True)

    save_fig(fig, fig_dir, "fig5_exp2_and_transfer")


def fig6_ope_and_manzano(cfg: dict, fig_dir: Path) -> None:
    m_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    agg = json.loads((m_dir / "main_loso_summary.json").read_text(encoding="utf-8"))
    manz = json.loads((m_dir / "manzano_external.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel A: Validity Check #1 (Behavior FQE vs Empirical exact across 5 sectors)
    ax = axes[0]
    vc1 = agg["validity_check1_behavior"]
    emp_r = [d["emp_reward_h"] for d in vc1]
    fqe_r = [d["fqe_reward_h"] for d in vc1]
    ax.scatter(emp_r, fqe_r, s=85, color=PALETTE["navy"], zorder=4)
    sec_off = {1: (-18, 6), 2: (-18, 6), 3: (8, 4), 4: (-20, 6), 5: (-20, 6)}
    for d in vc1:
        ox, oy = sec_off.get(d["sector"], (6, 4))
        ax.annotate(f"S{d['sector']}", (d["emp_reward_h"], d["fqe_reward_h"]), xytext=(ox, oy), textcoords="offset points", fontsize=8.5)
    lo_v = min(emp_r + fqe_r) - 0.15
    hi_v = max(emp_r + fqe_r) + 0.15
    ax.plot([lo_v, hi_v], [lo_v, hi_v], "--", color=PALETTE["crimson"], lw=1.4, label="Ideal y = x")
    mae = float(np.mean([d["abs_err_reward"] for d in vc1]))
    sp = agg["validity_check3_spearman_s45"]
    rho_txt = f"Spearman ρ(FQE,WIS) = {sp['rho']:.2f}" if sp["rho"] is not None and np.isfinite(sp["rho"]) else ""
    ax.text(0.05, 0.90, f"Behavior FQE MAE = {mae:.3f}\n{rho_txt}", transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85), fontsize=8.5)
    ax.set_xlabel("Empirical Logged Hourly Return")
    ax.set_ylabel("FQE-Estimated Behavior Return")
    ax.set_title("(a) OPE Validity Check #1: Behavior Calibration")
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Manzano External Validation
    ax = axes[1]
    ms = manz["summary"]
    m_order = ["Logged_Threshold", "FAO56_ET", "Behavior_Cloning", "Offline_DQN", "Discrete_BCQ", "Discrete_IQL", "Discrete_CQL", "Discrete_CQL+Safety"]
    m_lbls = [SHORT_LABELS[m] for m in m_order]
    m_rews = [ms[m]["fqe_reward_h"] for m in m_order]
    m_cols = [PALETTE["slate"], PALETTE["sky"], "#6B7280", PALETTE["crimson"], PALETTE["purple"], PALETTE["amber"], PALETTE["navy"], PALETTE["teal"]]
    x = np.arange(len(m_order))
    ax.bar(x, m_rews, color=m_cols, alpha=0.9)
    ax.axhline(m_rews[0], color=PALETTE["slate"], ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("\n", " ") for l in m_lbls], rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("FQE Hourly Return (Manzano Test)")
    ax.set_title("(b) External Validation: Manzano Strawberry (|A|=2)")

    save_fig(fig, fig_dir, "fig6_ope_and_manzano")


def export_summary_tables(cfg: dict, fig_dir: Path) -> None:
    m_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    agg = json.loads((m_dir / "main_loso_summary.json").read_text(encoding="utf-8"))
    rows = []
    for m, d in agg["summary_methods"].items():
        rows.append({
            "Method": m,
            "FQE_Return_h": f"{d['fqe_reward_h']['mean']:.3f} [{d['fqe_reward_h']['ci95_lo']:.3f}, {d['fqe_reward_h']['ci95_hi']:.3f}]",
            "Water_Saving_FQE_pct": f"{d['water_saving_fqe_pct']['mean']:+.1f}% [{d['water_saving_fqe_pct']['ci95_lo']:+.1f}, {d['water_saving_fqe_pct']['ci95_hi']:+.1f}]",
            "Water_Saving_Direct_pct": f"{d['water_saving_direct_pct']['mean']:+.1f}%",
            "Below_MAD_pct": f"{d['fqe_below_mad_pct']['mean']:.1f}% ({d['delta_below_mad_pp']['mean']:+.2f} pp)",
            "Above_FC_pct": f"{d['fqe_above_fc_pct']['mean']:.1f}%",
            "OOD_Rate_pct": f"{d['ood_action_rate']['mean']*100:.1f}%",
            "WIS_ESS": f"{d['wis_ess_mean']['mean']:.1f}",
            "Safety_Trigger_pct": f"{d['any_trigger_rate']['mean']*100:.1f}%",
        })
    pd.DataFrame(rows).to_csv(m_dir / "table_exp1_main.csv", index=False)
    print(f"  Saved {m_dir / 'table_exp1_main.csv'}")


def main():
    cfg = load_config()
    fig_dir = Path(cfg["paths"]["results_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    print("=== GENERATING PUBLICATION FIGURES & TABLES ===")
    fig1_gate1(cfg, fig_dir)
    fig2_gate2(cfg, fig_dir)
    fig3_main_comparison(cfg, fig_dir)
    fig4_alpha_and_pareto(cfg, fig_dir)
    fig5_exp2_and_transfer(cfg, fig_dir)
    fig6_ope_and_manzano(cfg, fig_dir)
    export_summary_tables(cfg, fig_dir)
    print("=== ALL FIGURES & TABLES GENERATED ===")


if __name__ == "__main__":
    main()
