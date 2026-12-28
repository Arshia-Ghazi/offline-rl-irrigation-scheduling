"""Offline RL experimental suite for precision irrigation scheduling.

Runs 5-fold Leave-One-Sector-Out (LOSO) benchmarks across Adamo et al. (2026)
(Exp. 1-4 and ablations) and external validation on Manzano et al. (2023).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

from src.config import load_config
from src.mdp_dataset import (
    get_feature_cols,
    compute_reward_scales,
    compute_rewards,
    fit_behavior_policy,
    cross_fit_behavior_proba,
)
from src.policies import (
    FAO56RulePolicy,
    LoggedBehaviorPolicy,
    SafetyLayerWrapper,
    train_d3rlpy_policy,
    train_discrete_iql,
)
from src.ope import (
    DiscreteFQE,
    extract_contiguous_windows,
    compute_pd_wis,
    supplementary_root_zone_rollout,
    bootstrap_ci,
    paired_wilcoxon_test,
    spearman_rank_agreement,
)
from src.root_zone import simulate_root_zone


SIGNAL_NAMES = ["reward", "water", "below_mad", "above_fc", "drainage_mm"]


def split_train_val_chronological(df_train_sectors: pd.DataFrame, val_frac: float = 0.20):
    tr_parts, va_parts = [], []
    for _, grp in df_train_sectors.groupby("sector", sort=True):
        cut = int(len(grp) * (1.0 - val_frac))
        tr_parts.append(grp.iloc[:cut])
        va_parts.append(grp.iloc[cut:])
    return pd.concat(tr_parts, ignore_index=True), pd.concat(va_parts, ignore_index=True)


def make_signals(df: pd.DataFrame, rewards: np.ndarray, use_obs_fallback: bool = True) -> np.ndarray:
    bm_col = "below_mad_obs_next" if use_obs_fallback else "below_mad_next"
    af_col = "above_fc_obs_next" if use_obs_fallback else "above_fc_next"
    # Use directly measured liters under Gate 1 fallback; calibrated water_mm in root-zone mode
    w_col = "liters" if use_obs_fallback else "water_mm"
    return np.ascontiguousarray(
        np.stack(
            [
                rewards,
                df[w_col].to_numpy(dtype=float),
                df[bm_col].to_numpy(dtype=float),
                df[af_col].to_numpy(dtype=float),
                df["drainage_mm"].to_numpy(dtype=float),
            ],
            axis=1,
        ).astype(np.float32)
    )


def evaluate_policy_full(
    policy,
    df_eval: pd.DataFrame,
    fcols: list[str],
    rewards_eval: np.ndarray,
    p_beh_s: np.ndarray,
    p_beh_sn: np.ndarray,
    n_actions: int,
    rep_minutes: np.ndarray,
    scfg: dict,
    phi_dict: dict | None,
    gamma: float = 0.99,
    wis_eps: float = 0.05,
    wis_clip: float = 10.0,
    tau: float = 0.05,
    fqe_steps: int = 8000,
    fqe_tau: float = 0.08,
    use_obs_fallback: bool = True,
    seed: int = 42,
    run_sim_rollout: bool = False,
    df_sector_raw: pd.DataFrame | None = None,
    scales: dict | None = None,
    weights: dict | None = None,
    is_logged_behavior: bool = False,
    is_all_zero: bool = False,
    full_cols_for_behavior: list[str] | None = None,
    behavior_proba_fn_for_sim=None,
) -> dict:
    """Evaluate a policy on df_eval with converged bounded FQE, PD-WIS, OOD rate, and optional rollout."""
    s_ev = df_eval[[f"s_{c}" for c in fcols]].to_numpy(dtype=np.float32)
    sn_ev = df_eval[[f"sn_{c}" for c in fcols]].to_numpy(dtype=np.float32)
    a_ev = df_eval["action"].to_numpy(dtype=np.int64)
    sigs_ev = make_signals(df_eval, rewards_eval, use_obs_fallback=use_obs_fallback)

    b_cols = full_cols_for_behavior or fcols
    s_beh = df_eval[[f"s_{c}" for c in b_cols]].to_numpy(dtype=np.float32)
    sn_beh = df_eval[[f"sn_{c}" for c in b_cols]].to_numpy(dtype=np.float32)

    safety_diag = {"stage1_trigger_rate": 0.0, "stage2_trigger_rate": 0.0, "any_trigger_rate": 0.0}
    if is_logged_behavior:
        pi_s_eval = p_beh_s
        pi_sn_eval = p_beh_sn
        pi_s_soft = p_beh_s
        ood_rate = 0.0
        irr_rate = float(np.mean(1.0 - p_beh_s[:, 0]))
        action_dist = {str(k): float(np.mean(p_beh_s[:, k])) for k in range(n_actions)}
        expected_rep_min = float(df_eval["irr_min"].mean())
    elif is_all_zero:
        pi_s_eval = np.zeros((len(s_ev), n_actions), dtype=float); pi_s_eval[:, 0] = 1.0
        pi_sn_eval = np.zeros((len(sn_ev), n_actions), dtype=float); pi_sn_eval[:, 0] = 1.0
        pi_s_soft = np.full((len(s_ev), n_actions), wis_eps / max(n_actions - 1, 1), dtype=float)
        pi_s_soft[:, 0] = 1.0 - wis_eps
        ood_rate = float(np.mean(p_beh_s[:, 0] < tau))
        irr_rate = 0.0
        action_dist = {str(k): (1.0 if k == 0 else 0.0) for k in range(n_actions)}
        expected_rep_min = 0.0
    elif getattr(policy, "stochastic_bc", False):
        # Evaluate Behavior Cloning stochastically using learned softmax distribution
        pi_s_eval = policy.predict_proba(s_ev, eps=0.0, n_actions=n_actions)
        pi_sn_eval = policy.predict_proba(sn_ev, eps=0.0, n_actions=n_actions)
        pi_s_soft = pi_s_eval
        ood_rate = float(np.mean(np.sum(pi_s_eval * (p_beh_s < tau), axis=1)))
        irr_rate = float(np.mean(1.0 - pi_s_eval[:, 0]))
        action_dist = {str(k): float(np.mean(pi_s_eval[:, k])) for k in range(n_actions)}
        expected_rep_min = float(np.mean(pi_s_eval @ rep_minutes))
    elif hasattr(policy, "predict_with_diagnostics"):
        chosen_a, safety_diag = policy.predict_with_diagnostics(s_ev, full_states_for_behavior=s_beh)
        chosen_an = policy.predict(sn_ev, full_states_for_behavior=sn_beh)
        pi_s_eval = np.zeros((len(s_ev), n_actions), dtype=float)
        pi_s_eval[np.arange(len(s_ev)), chosen_a] = 1.0
        pi_sn_eval = np.zeros((len(sn_ev), n_actions), dtype=float)
        pi_sn_eval[np.arange(len(sn_ev)), chosen_an] = 1.0
        pi_s_soft = policy.predict_proba(s_ev, eps=wis_eps, n_actions=n_actions, full_states_for_behavior=s_beh)
        ood_rate = float(np.mean(p_beh_s[np.arange(len(s_ev)), chosen_a] < tau))
        irr_rate = float(np.mean(chosen_a > 0))
        action_dist = {str(k): float(np.mean(chosen_a == k)) for k in range(n_actions)}
        expected_rep_min = float(np.mean(rep_minutes[chosen_a]))
    else:
        chosen_a = policy.predict(s_ev)
        pi_s_eval = policy.predict_proba(s_ev, eps=0.0, n_actions=n_actions)
        pi_sn_eval = policy.predict_proba(sn_ev, eps=0.0, n_actions=n_actions)
        pi_s_soft = policy.predict_proba(s_ev, eps=wis_eps, n_actions=n_actions)
        ood_rate = float(np.mean(p_beh_s[np.arange(len(s_ev)), chosen_a] < tau))
        irr_rate = float(np.mean(chosen_a > 0))
        action_dist = {str(k): float(np.mean(chosen_a == k)) for k in range(n_actions)}
        expected_rep_min = float(np.mean(rep_minutes[chosen_a]))

    # 1. Converged Bounded Component-wise FQE
    fqe = DiscreteFQE(
        state_dim=s_ev.shape[1],
        n_actions=n_actions,
        n_targets=len(SIGNAL_NAMES),
        hidden=128,
        gamma=gamma,
        lr=2e-3,
        tau=fqe_tau,
        device="cpu",
    )
    hourly_per_state = fqe.fit_and_evaluate(
        s=s_ev,
        a=a_ev,
        signals=sigs_ev,
        sn=sn_ev,
        pi_next_probs=pi_sn_eval,
        s_eval=s_ev,
        pi_eval_probs=pi_s_eval,
        n_steps=fqe_steps,
        batch_size=min(256, len(s_ev)),
        seed=seed,
    )
    fqe_means = hourly_per_state.mean(axis=0)
    fqe_dict = {
        "fqe_reward_h": float(fqe_means[0]),
        "fqe_water_h": float(max(0.0, fqe_means[1])),  # L/h in obs mode, mm/h in RZ mode
        "fqe_below_mad_pct": float(np.clip(fqe_means[2] * 100.0, 0.0, 100.0)),
        "fqe_above_fc_pct": float(np.clip(fqe_means[3] * 100.0, 0.0, 100.0)),
        "fqe_drainage_mm_h": float(max(0.0, fqe_means[4])),
    }

    # Block-level (24-step) FQE summaries for paired block bootstrap CIs
    n_blk = len(hourly_per_state) // 24
    if n_blk >= 1:
        blk_means = hourly_per_state[: n_blk * 24].reshape(n_blk, 24, -1).mean(axis=1)
        block_rew = blk_means[:, 0].tolist()
        block_wat = np.maximum(0.0, blk_means[:, 1]).tolist()
        block_mad = np.clip(blk_means[:, 2] * 100.0, 0.0, 100.0).tolist()
    else:
        block_rew, block_wat, block_mad = [fqe_dict["fqe_reward_h"]], [fqe_dict["fqe_water_h"]], [fqe_dict["fqe_below_mad_pct"]]

    # Immediate expected water from chosen actions (measured L/h in obs mode, mm/h in RZ mode)
    flow_lpm = float(scfg.get("flow_rate_lpm", 1.1))
    area_wet = float(phi_dict["area_wet_m2"]) if phi_dict is not None else 10.0
    if is_logged_behavior:
        direct_irr_min_h = float(df_eval["irr_min"].mean())
        direct_water_h = float(df_eval["liters"].mean()) if use_obs_fallback else float(df_eval["water_mm"].mean())
    else:
        direct_irr_min_h = expected_rep_min
        direct_liters_h = expected_rep_min * flow_lpm
        direct_water_h = float(direct_liters_h) if use_obs_fallback else float(direct_liters_h / max(area_wet, 0.1))

    # 2. Per-Decision WIS over contiguous 24h windows (using strictly out-of-sample p_beh_s!)
    windows = extract_contiguous_windows(df_eval, window_len=24)
    wis_res = compute_pd_wis(
        windows=windows,
        actions_logged=a_ev,
        signals=sigs_ev,
        pi_target_probs=pi_s_soft,
        pi_beh_probs=p_beh_s,
        gamma=gamma,
        weight_clip=wis_clip,
    )
    wis_h = wis_res["hourly_wis"]
    wis_dict = {
        "wis_n_windows": int(wis_res["n_windows"]),
        "wis_ess_mean": float(wis_res["ess_mean"]) if np.isfinite(wis_res["ess_mean"]) else None,
        "wis_ess_final": float(wis_res["ess_final"]) if np.isfinite(wis_res["ess_final"]) else None,
        "wis_ess_min": float(wis_res["ess_min"]) if np.isfinite(wis_res["ess_min"]) else None,
        "wis_reward_h": float(wis_h[0]) if np.isfinite(wis_h[0]) else None,
        "wis_water_h": float(wis_h[1]) if np.isfinite(wis_h[1]) else None,
        "wis_below_mad_pct": float(wis_h[2] * 100.0) if np.isfinite(wis_h[2]) else None,
        "wis_above_fc_pct": float(wis_h[3] * 100.0) if np.isfinite(wis_h[3]) else None,
        "wis_drainage_mm_h": float(wis_h[4]) if np.isfinite(wis_h[4]) else None,
    }

    out = {
        **fqe_dict,
        **wis_dict,
        "direct_irr_min_h": direct_irr_min_h,
        "direct_water_h": direct_water_h,
        "ood_action_rate": ood_rate,
        "irr_action_rate": irr_rate,
        "action_dist": action_dist,
        **safety_diag,
        "_block_rew": block_rew,
        "_block_wat": block_wat,
        "_block_mad": block_mad,
    }

    if run_sim_rollout and df_sector_raw is not None and phi_dict is not None and scales is not None and weights is not None:
        sim_m = supplementary_root_zone_rollout(
            policy=policy,
            df_sector=df_sector_raw,
            phi_dict=phi_dict,
            scfg=scfg,
            feature_cols=fcols,
            rep_minutes=rep_minutes,
            scales=scales,
            weights=weights,
            behavior_proba_fn=behavior_proba_fn_for_sim,
            full_cols=b_cols,
        )
        out.update(sim_m)

    return out


def strip_blocks(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_block_")}


# ---------------------------------------------------------------------------
# Phase 1: Main LOSO Experiment (Fold Worker)
# ---------------------------------------------------------------------------
def run_main_fold(args: tuple) -> dict:
    test_sector, cfg_dict = args
    torch.set_num_threads(2)
    t_fold = time.time()

    proc_dir = Path(cfg_dict["paths"]["processed_dir"]) / "adamo"
    g1_report = json.loads((Path(cfg_dict["paths"]["results_dir"]) / "gate1_root_zone" / "gate1_report.json").read_text(encoding="utf-8"))
    g2_report = json.loads((Path(cfg_dict["paths"]["results_dir"]) / "gate2_coverage" / "gate2_report.json").read_text(encoding="utf-8"))

    n_actions = 3
    rep_minutes = np.array(g2_report["adamo"][f"n_actions_{n_actions}"]["pooled"]["rep_minutes"], dtype=float)
    df_all = pd.read_parquet(proc_dir / f"transitions_1h_A{n_actions}.parquet")
    df_sector_raw = pd.read_parquet(proc_dir / f"sector_{test_sector}_with_rz.parquet")
    scfg = cfg_dict["sites"]["adamo"]["sectors"][test_sector]
    phi_dict = g1_report["adamo"][str(test_sector)]["phi_best"]

    fcols = get_feature_cols("sensor_only", include_future_rain=True)
    gamma = float(cfg_dict["mdp"]["gamma"])
    weights = cfg_dict["mdp"]["reward_weights"]
    tau = float(cfg_dict["mdp"]["support_tau"])
    wis_eps = float(cfg_dict["mdp"]["wis_eps"])
    wis_clip = float(cfg_dict["mdp"]["wis_clip"])
    seeds = list(cfg_dict["training"]["seeds"])
    alphas = list(cfg_dict["training"]["cql_alphas"])
    n_steps = int(cfg_dict["training"]["n_steps"])
    tgt_int = int(cfg_dict["training"]["target_update_interval"])
    fqe_steps = int(cfg_dict["training"]["fqe_n_steps"])
    fqe_tau = float(cfg_dict["training"]["fqe_tau"])

    df_train_all = df_all[df_all["sector"] != test_sector].reset_index(drop=True)
    df_test = df_all[df_all["sector"] == test_sector].reset_index(drop=True)
    df_tr_in, df_val = split_train_val_chronological(df_train_all, val_frac=float(cfg_dict["training"]["val_tail_frac"]))

    # Reward scales strictly from train_inner (measured liters; zero Gate 1 leakage!)
    scales = compute_reward_scales(df_tr_in, use_obs_fallback=True)
    scales_rz_for_sim = compute_reward_scales(df_tr_in, use_obs_fallback=False)
    r_tr_in = compute_rewards(df_tr_in, scales, weights, include_drainage=False, use_obs_fallback=True)
    r_val = compute_rewards(df_val, scales, weights, include_drainage=False, use_obs_fallback=True)
    r_train_all = compute_rewards(df_train_all, scales, weights, include_drainage=False, use_obs_fallback=True)
    r_test = compute_rewards(df_test, scales, weights, include_drainage=False, use_obs_fallback=True)

    s_cols = [f"s_{c}" for c in fcols]
    sn_cols = [f"sn_{c}" for c in fcols]

    # Training-pool Platt-calibrated behavior policy (used ONLY for safety Stage-1 & val OPE)
    _, pred_beh_train, cal_tr_ok = fit_behavior_policy(
        df_tr_in[s_cols].to_numpy(dtype=float),
        df_tr_in["action"].to_numpy(dtype=int),
        df_val[s_cols].to_numpy(dtype=float),
        df_val["action"].to_numpy(dtype=int),
        n_actions=n_actions,
        seed=42,
    )
    assert cal_tr_ok, "Platt calibration failed on training behavior policy!"
    p_beh_val_s = pred_beh_train(df_val[s_cols].to_numpy(dtype=float))
    p_beh_val_sn = pred_beh_train(df_val[sn_cols].to_numpy(dtype=float))

    # Out-of-sample 5-fold blocked cross-fitted behavior probabilities on df_test
    p_beh_test_s, p_beh_test_sn = cross_fit_behavior_proba(
        df_test[s_cols].to_numpy(dtype=float),
        df_test[sn_cols].to_numpy(dtype=float),
        df_test["action"].to_numpy(dtype=int),
        n_actions=n_actions,
        n_splits=5,
        seed=42,
    )
    # Also fit a standalone test behavior function ONLY for VC4 supplementary rollout simulation
    cut_t = int(len(df_test) * 0.8)
    _, pred_beh_test_sim, _ = fit_behavior_policy(
        df_test[s_cols].iloc[:cut_t].to_numpy(float), df_test["action"].iloc[:cut_t].to_numpy(int),
        df_test[s_cols].iloc[cut_t:].to_numpy(float), df_test["action"].iloc[cut_t:].to_numpy(int),
        n_actions=n_actions, seed=42,
    )

    # Exact empirical test metrics (ground truth for VC1)
    empirical_test = {
        "n_transitions": int(len(df_test)),
        "emp_reward_h": float(np.mean(r_test)),
        "emp_water_L_h": float(df_test["liters"].mean()),
        "emp_irr_min_h": float(df_test["irr_min"].mean()),
        "emp_below_mad_pct": float(df_test["below_mad_obs_next"].mean() * 100.0),
        "emp_above_fc_pct": float(df_test["above_fc_obs_next"].mean() * 100.0),
        "emp_drainage_mm_h": float(df_test["drainage_mm"].mean()),
        "emp_irr_action_rate": float((df_test["action"] > 0).mean()),
    }

    # --- VC0: All-Zero Policy Sanity Check (must verify FQE water -> ~0.0 L/h!) ---
    eval_vc0_zero = evaluate_policy_full(
        None, df_test, fcols, r_test, p_beh_test_s, p_beh_test_sn, n_actions, rep_minutes,
        scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
        fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=42, is_all_zero=True,
    )
    vc0_sav = 100.0 * (empirical_test["emp_water_L_h"] - eval_vc0_zero["fqe_water_h"]) / max(empirical_test["emp_water_L_h"], 1e-6)
    print(f"[Fold S{test_sector}] VC0 All-Zero FQE: water={eval_vc0_zero['fqe_water_h']:.4f} L/h (emp={empirical_test['emp_water_L_h']:.3f}, sav={vc0_sav:.2f}%), <MAD={eval_vc0_zero['fqe_below_mad_pct']:.1f}% (emp={empirical_test['emp_below_mad_pct']:.1f}%)", flush=True)

    # --- STEP A: CQL alpha selection on val_tail + Exp 3a sweep ---
    s_in = df_tr_in[s_cols].to_numpy(dtype=np.float32)
    sn_in = df_tr_in[sn_cols].to_numpy(dtype=np.float32)
    a_in = df_tr_in["action"].to_numpy(dtype=np.int64)
    to_in = df_tr_in["terminal"].to_numpy(dtype=np.float32)

    alpha_val_scores = {}
    alpha_test_sweep = {}
    for alpha in [0.0] + alphas:
        pol_a = train_d3rlpy_policy(
            "DQN" if alpha == 0.0 else "CQL",
            s_in, a_in, r_tr_in, sn_in, to_in,
            n_actions=n_actions, seed=42, n_steps=n_steps, alpha=alpha, gamma=gamma,
            target_update_interval=tgt_int,
        )
        val_ev = evaluate_policy_full(
            pol_a, df_val, fcols, r_val, p_beh_val_s, p_beh_val_sn, n_actions, rep_minutes,
            scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
            fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=42,
        )
        test_ev = evaluate_policy_full(
            pol_a, df_test, fcols, r_test, p_beh_test_s, p_beh_test_sn, n_actions, rep_minutes,
            scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
            fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=42,
        )
        alpha_val_scores[str(alpha)] = strip_blocks(val_ev)
        alpha_test_sweep[str(alpha)] = strip_blocks(test_ev)

    best_alpha = max(alphas, key=lambda a_val: alpha_val_scores[str(a_val)]["fqe_reward_h"])
    print(f"[Fold S{test_sector}] Selected alpha*={best_alpha} via val FQE ({time.time()-t_fold:.0f}s elapsed)", flush=True)

    # --- STEP B: Experiment 1 & Experiment 4 (5 seeds) ---
    fao_pol = FAO56RulePolicy(fcols, n_actions=n_actions, rep_minutes=rep_minutes)
    beh_pol_sim = LoggedBehaviorPolicy(pred_beh_test_sim, n_actions=n_actions)

    eval_logged_test = evaluate_policy_full(
        beh_pol_sim, df_test, fcols, r_test, p_beh_test_s, p_beh_test_sn, n_actions, rep_minutes,
        scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
        fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=42, is_logged_behavior=True,
        run_sim_rollout=True, df_sector_raw=df_sector_raw, scales=scales_rz_for_sim, weights=weights,
    )
    eval_logged_val = evaluate_policy_full(
        None, df_val, fcols, r_val, p_beh_val_s, p_beh_val_sn, n_actions, rep_minutes,
        scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
        fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=42, is_logged_behavior=True,
    )
    eval_fao_test = evaluate_policy_full(
        fao_pol, df_test, fcols, r_test, p_beh_test_s, p_beh_test_sn, n_actions, rep_minutes,
        scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
        fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=42,
        run_sim_rollout=True, df_sector_raw=df_sector_raw, scales=scales_rz_for_sim, weights=weights,
    )

    s_tr = df_train_all[s_cols].to_numpy(dtype=np.float32)
    sn_tr = df_train_all[sn_cols].to_numpy(dtype=np.float32)
    a_tr = df_train_all["action"].to_numpy(dtype=np.int64)
    to_tr = df_train_all["terminal"].to_numpy(dtype=np.float32)

    methods_per_seed: dict[str, list[dict]] = {
        "Behavior_Cloning": [],
        "Offline_DQN": [],
        "Offline_DQN+Safety": [],
        "Discrete_BCQ": [],
        "Discrete_IQL": [],
        "Discrete_CQL": [],
        "Discrete_CQL+Safety": [],
    }
    cql_val_returns = []

    for seed in seeds:
        pol_bc = train_d3rlpy_policy("BC", s_tr, a_tr, r_train_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps, gamma=gamma, target_update_interval=tgt_int)
        pol_dqn = train_d3rlpy_policy("DQN", s_tr, a_tr, r_train_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps, gamma=gamma, target_update_interval=tgt_int)
        pol_bcq = train_d3rlpy_policy(
            "BCQ", s_tr, a_tr, r_train_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps,
            gamma=gamma, bcq_flexibility=float(cfg_dict["training"]["bcq_action_flexibility"]),
            target_update_interval=tgt_int,
        )
        pol_iql = train_discrete_iql(
            s_tr, a_tr, r_train_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps,
            gamma=gamma, expectile=float(cfg_dict["training"]["iql_expectile"]),
            beta=float(cfg_dict["training"]["iql_beta"]),
        )
        pol_cql = train_d3rlpy_policy(
            "CQL", s_tr, a_tr, r_train_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps,
            gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
        )
        pol_cql_safe = SafetyLayerWrapper(pol_cql, pred_beh_train, fao_pol, fcols, tau=tau, n_actions=n_actions)
        pol_dqn_safe = SafetyLayerWrapper(pol_dqn, pred_beh_train, fao_pol, fcols, tau=tau, n_actions=n_actions)

        # Validation transfer check (Exp 4)
        pol_cql_val = train_d3rlpy_policy(
            "CQL", s_in, a_in, r_tr_in, sn_in, to_in, n_actions, seed=seed, n_steps=n_steps,
            gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
        )
        ev_cql_val = evaluate_policy_full(
            pol_cql_val, df_val, fcols, r_val, p_beh_val_s, p_beh_val_sn, n_actions, rep_minutes,
            scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
            fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=seed,
        )
        cql_val_returns.append(ev_cql_val["fqe_reward_h"])

        for mname, pol in [
            ("Behavior_Cloning", pol_bc),
            ("Offline_DQN", pol_dqn),
            ("Offline_DQN+Safety", pol_dqn_safe),
            ("Discrete_BCQ", pol_bcq),
            ("Discrete_IQL", pol_iql),
            ("Discrete_CQL", pol_cql),
            ("Discrete_CQL+Safety", pol_cql_safe),
        ]:
            ev = evaluate_policy_full(
                pol, df_test, fcols, r_test, p_beh_test_s, p_beh_test_sn, n_actions, rep_minutes,
                scfg, phi_dict, gamma=gamma, wis_eps=wis_eps, wis_clip=wis_clip, tau=tau,
                fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=True, seed=seed,
                run_sim_rollout=(seed == seeds[0]),
                df_sector_raw=df_sector_raw, scales=scales_rz_for_sim, weights=weights,
                behavior_proba_fn_for_sim=pred_beh_train,
            )
            ev["seed"] = seed
            methods_per_seed[mname].append(ev)

        print(f"[Fold S{test_sector}] Seed {seed} done ({time.time()-t_fold:.0f}s elapsed)", flush=True)

    return {
        "test_sector": test_sector,
        "crop": scfg["label"],
        "selected_alpha": best_alpha,
        "empirical_test": empirical_test,
        "eval_vc0_zero": strip_blocks(eval_vc0_zero),
        "eval_logged_test": eval_logged_test,
        "eval_logged_val": strip_blocks(eval_logged_val),
        "eval_fao_test": eval_fao_test,
        "cql_val_fqe_returns": cql_val_returns,
        "alpha_val_scores": alpha_val_scores,
        "alpha_test_sweep": alpha_test_sweep,
        "methods_per_seed": methods_per_seed,
    }


def summarize_main_results(fold_results: list[dict], cfg: dict) -> dict:
    """Aggregate LOSO results with BOTH fold-level and 24h-block-level paired bootstrap 95% CIs."""
    all_methods = [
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
    metric_keys = [
        "fqe_reward_h",
        "fqe_water_h",
        "fqe_below_mad_pct",
        "fqe_above_fc_pct",
        "fqe_drainage_mm_h",
        "direct_water_h",
        "direct_irr_min_h",
        "ood_action_rate",
        "irr_action_rate",
        "stage1_trigger_rate",
        "stage2_trigger_rate",
        "any_trigger_rate",
        "wis_reward_h",
        "wis_ess_mean",
        "sim_reward_h",
        "sim_water_total_mm",
        "sim_below_mad_pct",
        "sim_drainage_total_mm",
    ]
    n_boot = int(cfg["training"]["bootstrap_resamples"])

    per_fold_table = {}
    summary = {}
    for m in all_methods:
        fold_means = []
        blk_d_rew_all, blk_d_mad_all, blk_wsav_num, blk_wsav_den = [], [], [], []
        for fr in fold_results:
            z = fr["test_sector"]
            log_rec = fr["eval_logged_test"]
            if m == "Logged_Threshold":
                recs = [log_rec]
            elif m == "FAO56_ET":
                recs = [fr["eval_fao_test"]]
            else:
                recs = fr["methods_per_seed"][m]

            fm = {"sector": z}
            for k in metric_keys:
                vals = [r[k] for r in recs if k in r and r[k] is not None and np.isfinite(r[k])]
                fm[k] = float(np.mean(vals)) if vals else np.nan

            log_w_fqe = log_rec["fqe_water_h"]
            log_w_dir = log_rec["direct_water_h"]
            log_mad = log_rec["fqe_below_mad_pct"]
            log_rew = log_rec["fqe_reward_h"]
            fm["paired_delta_reward"] = float(fm["fqe_reward_h"] - log_rew)
            fm["water_saving_fqe_pct"] = float(100.0 * (log_w_fqe - fm["fqe_water_h"]) / max(log_w_fqe, 1e-6))
            fm["water_saving_direct_pct"] = float(100.0 * (log_w_dir - fm["direct_water_h"]) / max(log_w_dir, 1e-6))
            fm["delta_below_mad_pp"] = float(fm["fqe_below_mad_pct"] - log_mad)
            fold_means.append(fm)

            # Collect 24h block-level paired differences across seeds -> averaged per block
            b_rew = np.mean([r["_block_rew"] for r in recs], axis=0)
            b_wat = np.mean([r["_block_wat"] for r in recs], axis=0)
            b_mad = np.mean([r["_block_mad"] for r in recs], axis=0)
            b_log_rew = np.array(log_rec["_block_rew"], dtype=float)
            b_log_wat = np.array(log_rec["_block_wat"], dtype=float)
            b_log_mad = np.array(log_rec["_block_mad"], dtype=float)
            blk_d_rew_all.extend((b_rew - b_log_rew).tolist())
            blk_d_mad_all.extend((b_mad - b_log_mad).tolist())
            # Sector-normalized per-block water saving contribution
            blk_wsav_num.extend((b_log_wat - b_wat).tolist())
            blk_wsav_den.extend(b_log_wat.tolist())

        per_fold_table[m] = fold_means
        msum = {}
        for k in metric_keys + ["paired_delta_reward", "water_saving_fqe_pct", "water_saving_direct_pct", "delta_below_mad_pp"]:
            arr = np.array([fm[k] for fm in fold_means], dtype=float)
            mean_v, ci_lo, ci_hi = bootstrap_ci(arr, n_resamples=n_boot, seed=42)
            msum[k] = {"mean": mean_v, "sd": float(np.nanstd(arr)), "ci95_lo": ci_lo, "ci95_hi": ci_hi}

        # High-power 24h block-level paired bootstrap CIs (N_blocks ~ 460 across 5 sectors!)
        _, br_lo, br_hi = bootstrap_ci(np.array(blk_d_rew_all), n_resamples=n_boot, seed=42)
        _, bm_lo, bm_hi = bootstrap_ci(np.array(blk_d_mad_all), n_resamples=n_boot, seed=42)
        # Ratio bootstrap for volume-weighted water saving across all 24h blocks
        rng = np.random.default_rng(42)
        num_a = np.array(blk_wsav_num, dtype=float)
        den_a = np.array(blk_wsav_den, dtype=float)
        b_idx = rng.integers(0, len(num_a), size=(n_boot, len(num_a)))
        b_wsav = 100.0 * num_a[b_idx].sum(axis=1) / np.maximum(den_a[b_idx].sum(axis=1), 1e-8)
        msum["block_paired_delta_reward"] = {"n_blocks": len(num_a), "mean": float(np.mean(blk_d_rew_all)), "ci95_lo": br_lo, "ci95_hi": br_hi}
        msum["block_delta_below_mad_pp"] = {"n_blocks": len(num_a), "mean": float(np.mean(blk_d_mad_all)), "ci95_lo": bm_lo, "ci95_hi": bm_hi}
        msum["block_volume_water_saving_pct"] = {
            "n_blocks": len(num_a),
            "mean": float(100.0 * num_a.sum() / max(den_a.sum(), 1e-8)),
            "ci95_lo": float(np.percentile(b_wsav, 2.5)),
            "ci95_hi": float(np.percentile(b_wsav, 97.5)),
        }
        msum["wins_vs_logged"] = int(sum(1 for fm in fold_means if fm["paired_delta_reward"] > 0))
        summary[m] = msum

    # Paired Wilcoxon tests vs Logged_Threshold
    wilcoxon_tests = {}
    log_rew = np.array([fm["fqe_reward_h"] for fm in per_fold_table["Logged_Threshold"]])
    log_wat = np.array([fm["fqe_water_h"] for fm in per_fold_table["Logged_Threshold"]])
    log_mad = np.array([fm["fqe_below_mad_pct"] for fm in per_fold_table["Logged_Threshold"]])
    for m in ["Discrete_CQL", "Discrete_CQL+Safety", "Offline_DQN", "Offline_DQN+Safety", "Discrete_BCQ", "Discrete_IQL", "Behavior_Cloning", "FAO56_ET"]:
        m_rew = np.array([fm["fqe_reward_h"] for fm in per_fold_table[m]])
        m_wat = np.array([fm["fqe_water_h"] for fm in per_fold_table[m]])
        m_mad = np.array([fm["fqe_below_mad_pct"] for fm in per_fold_table[m]])
        wilcoxon_tests[m] = {
            "reward_vs_logged": paired_wilcoxon_test(m_rew, log_rew),
            "water_vs_logged": paired_wilcoxon_test(m_wat, log_wat),
            "below_mad_vs_logged": paired_wilcoxon_test(m_mad, log_mad),
        }

    # Validity Check #0 (All-Zero Convergence) & #1 (Behavior Calibration)
    vc0_zero = []
    vc1_errs = []
    for fr in fold_results:
        emp = fr["empirical_test"]
        lg = fr["eval_logged_test"]
        z0 = fr["eval_vc0_zero"]
        vc0_zero.append({
            "sector": fr["test_sector"],
            "emp_water_L_h": emp["emp_water_L_h"],
            "zero_fqe_water_L_h": z0["fqe_water_h"],
            "zero_water_saving_pct": float(100.0 * (emp["emp_water_L_h"] - z0["fqe_water_h"]) / max(emp["emp_water_L_h"], 1e-6)),
            "emp_below_mad_pct": emp["emp_below_mad_pct"],
            "zero_fqe_below_mad_pct": z0["fqe_below_mad_pct"],
        })
        vc1_errs.append({
            "sector": fr["test_sector"],
            "emp_reward_h": emp["emp_reward_h"],
            "fqe_reward_h": lg["fqe_reward_h"],
            "abs_err_reward": abs(emp["emp_reward_h"] - lg["fqe_reward_h"]),
            "emp_water_L_h": emp["emp_water_L_h"],
            "fqe_water_L_h": lg["fqe_water_h"],
            "emp_below_mad_pct": emp["emp_below_mad_pct"],
            "fqe_below_mad_pct": lg["fqe_below_mad_pct"],
        })

    # VC3 Spearman (S4 & S5 where 24h windows exist)
    fqe_for_sp, wis_for_sp = {}, {}
    for m in all_methods:
        f_vals = [fm["fqe_reward_h"] for fm in per_fold_table[m] if fm["sector"] in (4, 5)]
        w_vals = [fm["wis_reward_h"] for fm in per_fold_table[m] if fm["sector"] in (4, 5) and np.isfinite(fm["wis_reward_h"])]
        if f_vals and w_vals:
            fqe_for_sp[m] = float(np.mean(f_vals))
            wis_for_sp[m] = float(np.mean(w_vals))
    vc3_spearman = spearman_rank_agreement(fqe_for_sp, wis_for_sp)

    # Exp 4: Cross-sector transfer
    exp4_transfer = []
    for fr in fold_results:
        val_r = float(np.mean(fr["cql_val_fqe_returns"]))
        test_r = float(np.mean([r["fqe_reward_h"] for r in fr["methods_per_seed"]["Discrete_CQL"]]))
        log_r = float(fr["eval_logged_test"]["fqe_reward_h"])
        log_val_r = float(fr["eval_logged_val"]["fqe_reward_h"])
        exp4_transfer.append({
            "sector": fr["test_sector"],
            "crop": fr["crop"],
            "selected_alpha": fr["selected_alpha"],
            "cql_val_reward_h": val_r,
            "cql_test_reward_h": test_r,
            "logged_val_reward_h": log_val_r,
            "logged_test_reward_h": log_r,
            "transfer_gap_raw": test_r - val_r,
            "cql_minus_logged_val": val_r - log_val_r,
            "cql_minus_logged_test": test_r - log_r,
        })

    # Exp 3a: Alpha sweep
    exp3a_alpha = {}
    for a_str in [str(x) for x in [0.0] + list(cfg["training"]["cql_alphas"])]:
        rews = [fr["alpha_test_sweep"][a_str]["fqe_reward_h"] for fr in fold_results]
        oods = [fr["alpha_test_sweep"][a_str]["ood_action_rate"] for fr in fold_results]
        mads = [fr["alpha_test_sweep"][a_str]["fqe_below_mad_pct"] for fr in fold_results]
        wsav = [
            100.0 * (fr["eval_logged_test"]["fqe_water_h"] - fr["alpha_test_sweep"][a_str]["fqe_water_h"])
            / max(fr["eval_logged_test"]["fqe_water_h"], 1e-6)
            for fr in fold_results
        ]
        wsav_dir = [
            100.0 * (fr["eval_logged_test"]["direct_water_h"] - fr["alpha_test_sweep"][a_str]["direct_water_h"])
            / max(fr["eval_logged_test"]["direct_water_h"], 1e-6)
            for fr in fold_results
        ]
        exp3a_alpha[a_str] = {
            "fqe_reward_h": float(np.mean(rews)),
            "ood_action_rate": float(np.mean(oods)),
            "fqe_below_mad_pct": float(np.mean(mads)),
            "water_saving_fqe_pct": float(np.mean(wsav)),
            "water_saving_direct_pct": float(np.mean(wsav_dir)),
        }

    return {
        "summary_methods": summary,
        "per_fold_table": per_fold_table,
        "wilcoxon_tests": wilcoxon_tests,
        "validity_check0_all_zero": vc0_zero,
        "validity_check1_behavior": vc1_errs,
        "validity_check3_spearman_s45": vc3_spearman,
        "exp4_transfer": exp4_transfer,
        "exp3a_alpha_sweep": exp3a_alpha,
    }


def run_phase_main(cfg: dict) -> None:
    res_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=== RUNNING PHASE MAIN (5 LOSO Folds x 5 Seeds) ===", flush=True)

    tasks = [(z, cfg) for z in [1, 2, 3, 4, 5]]
    with ProcessPoolExecutor(max_workers=5) as ex:
        fold_results = list(ex.map(run_main_fold, tasks))

    agg = summarize_main_results(fold_results, cfg)

    # Strip verbose per-block arrays before writing folds json
    clean_folds = []
    for fr in fold_results:
        cf = dict(fr)
        cf["eval_logged_test"] = strip_blocks(fr["eval_logged_test"])
        cf["eval_fao_test"] = strip_blocks(fr["eval_fao_test"])
        cf["methods_per_seed"] = {k: [strip_blocks(r) for r in v] for k, v in fr["methods_per_seed"].items()}
        clean_folds.append(cf)

    with open(res_dir / "main_loso_folds.json", "w", encoding="utf-8") as f:
        json.dump(clean_folds, f, indent=2)
    with open(res_dir / "main_loso_summary.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    print(f"\n=== PHASE MAIN COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)
    for m, d in agg["summary_methods"].items():
        print(
            f"  {m:22s} | Rew={d['fqe_reward_h']['mean']:+.3f} (d={d['paired_delta_reward']['mean']:+.3f}, {d['wins_vs_logged']}/5) | "
            f"WatSav(FQE)={d['water_saving_fqe_pct']['mean']:+.1f}% (Dir={d['water_saving_direct_pct']['mean']:+.1f}%) | "
            f"<MAD={d['fqe_below_mad_pct']['mean']:.1f}% (d={d['delta_below_mad_pp']['mean']:+.2f}pp) | "
            f"OOD={d['ood_action_rate']['mean']*100:.1f}% | ESS={d['wis_ess_mean']['mean']:.1f}"
        )


# ---------------------------------------------------------------------------
# Phase 2: Exp 2, Exp 3b, Pre-Registered Ablations, and Manzano (Flowmeter)
# ---------------------------------------------------------------------------
def run_exp2_fold(args: tuple) -> dict:
    test_sector, cfg_dict, best_alpha = args
    torch.set_num_threads(2)

    proc_dir = Path(cfg_dict["paths"]["processed_dir"]) / "adamo"
    g1_report = json.loads((Path(cfg_dict["paths"]["results_dir"]) / "gate1_root_zone" / "gate1_report.json").read_text(encoding="utf-8"))
    g2_report = json.loads((Path(cfg_dict["paths"]["results_dir"]) / "gate2_coverage" / "gate2_report.json").read_text(encoding="utf-8"))

    n_actions = 3
    rep_minutes = np.array(g2_report["adamo"][f"n_actions_{n_actions}"]["pooled"]["rep_minutes"], dtype=float)
    df_all = pd.read_parquet(proc_dir / f"transitions_1h_A{n_actions}.parquet")
    scfg = cfg_dict["sites"]["adamo"]["sectors"][test_sector]
    phi_dict = g1_report["adamo"][str(test_sector)]["phi_best"]

    gamma = float(cfg_dict["mdp"]["gamma"])
    weights = cfg_dict["mdp"]["reward_weights"]
    tau = float(cfg_dict["mdp"]["support_tau"])
    n_steps = int(cfg_dict["training"]["n_steps"])
    tgt_int = int(cfg_dict["training"]["target_update_interval"])
    fqe_steps = int(cfg_dict["training"]["fqe_n_steps"])
    fqe_tau = float(cfg_dict["training"]["fqe_tau"])
    seeds = list(cfg_dict["training"]["seeds"])[:3]

    df_tr = df_all[df_all["sector"] != test_sector].reset_index(drop=True)
    df_te = df_all[df_all["sector"] == test_sector].reset_index(drop=True)

    scales_rz = compute_reward_scales(df_tr, use_obs_fallback=False)
    scales_obs = compute_reward_scales(df_tr, use_obs_fallback=True)
    r_te_full_eval = compute_rewards(df_te, scales_rz, weights, include_drainage=True, use_obs_fallback=False)

    full_cols = get_feature_cols("full", True)
    p_beh_te_s, p_beh_te_sn = cross_fit_behavior_proba(
        df_te[[f"s_{c}" for c in full_cols]].to_numpy(float),
        df_te[[f"sn_{c}" for c in full_cols]].to_numpy(float),
        df_te["action"].to_numpy(int),
        n_actions=n_actions, n_splits=5, seed=42,
    )

    configs = [
        ("E2_A_SensorOnly", "sensor_only", False, True),
        ("E2_B_SensorLayers", "sensor_layers", False, False),
        ("E2_C_SensorLayersDrainState", "full", False, False),
        ("E2_D_FullWithDrainPenalty", "full", True, False),
    ]
    out = {"sector": test_sector, "variants": {}}
    out["logged_full_rz"] = strip_blocks(evaluate_policy_full(
        None, df_te, full_cols, r_te_full_eval, p_beh_te_s, p_beh_te_sn,
        n_actions, rep_minutes, scfg, phi_dict, gamma=gamma, tau=tau,
        fqe_steps=fqe_steps, fqe_tau=fqe_tau, use_obs_fallback=False, seed=42, is_logged_behavior=True,
    ))

    for vname, fmode, inc_drain, use_obs in configs:
        fcols = get_feature_cols(fmode, include_future_rain=True)
        s_tr = df_tr[[f"s_{c}" for c in fcols]].to_numpy(dtype=np.float32)
        sn_tr = df_tr[[f"sn_{c}" for c in fcols]].to_numpy(dtype=np.float32)
        a_tr = df_tr["action"].to_numpy(dtype=np.int64)
        to_tr = df_tr["terminal"].to_numpy(dtype=np.float32)
        r_tr = compute_rewards(
            df_tr, scales_obs if use_obs else scales_rz, weights,
            include_drainage=inc_drain, use_obs_fallback=use_obs,
        )
        recs = []
        for seed in seeds:
            pol = train_d3rlpy_policy(
                "CQL", s_tr, a_tr, r_tr, sn_tr, to_tr, n_actions, seed=seed,
                n_steps=n_steps, gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
            )
            ev = evaluate_policy_full(
                pol, df_te, fcols, r_te_full_eval, p_beh_te_s, p_beh_te_sn, n_actions, rep_minutes,
                scfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau,
                use_obs_fallback=False, seed=seed, full_cols_for_behavior=full_cols,
            )
            recs.append(strip_blocks(ev))
        out["variants"][vname] = recs

    # Top-20 Gate 1 ensemble sensitivity
    ens_path = Path(cfg_dict["paths"]["results_dir"]) / "gate1_root_zone" / f"adamo_s{test_sector}_ensemble.npy"
    ens_phi = np.load(ens_path)
    df_raw = pd.read_parquet(proc_dir / f"sector_{test_sector}_with_rz.parquet")
    dz_mm = np.array(scfg["root_depth_cm"], dtype=float) * 10.0
    scale = float(scfg["vwc_scale"]) / 100.0
    mad_vwc = float(scfg["madp"]) * scale
    fc_vwc = float(scfg["fc"]) * scale
    theta_sat = float(scfg["sp"]) * scale
    theta_obs = df_raw["theta_obs_vwc"].to_numpy(dtype=float)
    init_v = float(theta_obs[np.isfinite(theta_obs)][0])
    ens_drain, ens_bmad, ens_afc = [], [], []
    for phi in ens_phi:
        sim = simulate_root_zone(
            phi=phi, liters=df_raw["liters"].to_numpy(float),
            rain_mm=df_raw["rain_mm_h"].to_numpy(float), etc_mm=df_raw["etc_mm_h"].to_numpy(float),
            dz_mm=dz_mm, p_fao=float(scfg["p_fao"]), theta_sat_vwc=theta_sat,
            theta_init_vwc=init_v, theta_obs_vwc=theta_obs,
            nudging_gain=float(cfg_dict["root_zone_gate1"]["nudging_gain"]),
        )
        ens_drain.append(float(np.sum(sim["drainage_mm"])))
        ens_bmad.append(float(np.mean(sim["theta_rz"] < mad_vwc) * 100.0))
        ens_afc.append(float(np.mean(sim["theta_rz"] > fc_vwc) * 100.0))
    out["ensemble_sensitivity"] = {
        "n_members": int(len(ens_phi)),
        "drainage_mm_mean": float(np.mean(ens_drain)),
        "drainage_mm_sd": float(np.std(ens_drain)),
        "drainage_mm_iqr": float(np.percentile(ens_drain, 75) - np.percentile(ens_drain, 25)),
        "below_mad_pct_mean": float(np.mean(ens_bmad)),
        "below_mad_pct_sd": float(np.std(ens_bmad)),
        "above_fc_pct_mean": float(np.mean(ens_afc)),
        "above_fc_pct_sd": float(np.std(ens_afc)),
    }
    print(f"[Exp2 Fold S{test_sector}] done", flush=True)
    return out


def run_ablation_fold(args: tuple) -> dict:
    test_sector, cfg_dict, best_alpha = args
    torch.set_num_threads(2)

    proc_dir = Path(cfg_dict["paths"]["processed_dir"]) / "adamo"
    g1_report = json.loads((Path(cfg_dict["paths"]["results_dir"]) / "gate1_root_zone" / "gate1_report.json").read_text(encoding="utf-8"))
    g2_report = json.loads((Path(cfg_dict["paths"]["results_dir"]) / "gate2_coverage" / "gate2_report.json").read_text(encoding="utf-8"))
    scfg = cfg_dict["sites"]["adamo"]["sectors"][test_sector]
    phi_dict = g1_report["adamo"][str(test_sector)]["phi_best"]

    gamma = float(cfg_dict["mdp"]["gamma"])
    weights = cfg_dict["mdp"]["reward_weights"]
    tau = float(cfg_dict["mdp"]["support_tau"])
    n_steps = int(cfg_dict["training"]["n_steps"])
    tgt_int = int(cfg_dict["training"]["target_update_interval"])
    fqe_steps = int(cfg_dict["training"]["fqe_n_steps"])
    fqe_tau = float(cfg_dict["training"]["fqe_tau"])
    rep3 = np.array(g2_report["adamo"]["n_actions_3"]["pooled"]["rep_minutes"], dtype=float)
    rep2 = np.array(g2_report["adamo"]["n_actions_2"]["pooled"]["rep_minutes"], dtype=float)

    df_a3 = pd.read_parquet(proc_dir / "transitions_1h_A3.parquet")
    df_tr = df_a3[df_a3["sector"] != test_sector].reset_index(drop=True)
    df_te = df_a3[df_a3["sector"] == test_sector].reset_index(drop=True)
    fcols = get_feature_cols("sensor_only", True)
    s_cols = [f"s_{c}" for c in fcols]
    sn_cols = [f"sn_{c}" for c in fcols]
    scales = compute_reward_scales(df_tr, use_obs_fallback=True)
    r_tr = compute_rewards(df_tr, scales, weights, include_drainage=False, use_obs_fallback=True)
    r_te = compute_rewards(df_te, scales, weights, include_drainage=False, use_obs_fallback=True)

    p_beh_te_s, p_beh_te_sn = cross_fit_behavior_proba(
        df_te[s_cols].to_numpy(float), df_te[sn_cols].to_numpy(float), df_te["action"].to_numpy(int),
        n_actions=3, n_splits=5, seed=42,
    )
    res = {"sector": test_sector}

    # --- 1. Exp 3b: Coverage restriction ---
    cut_t = int(len(df_te) * 0.8)
    df_te_in, df_te_out = df_te.iloc[:cut_t].reset_index(drop=True), df_te.iloc[cut_t:].reset_index(drop=True)
    sc_s = compute_reward_scales(df_te_in, use_obs_fallback=True)
    r_te_in = compute_rewards(df_te_in, sc_s, weights, include_drainage=False, use_obs_fallback=True)
    r_te_out = compute_rewards(df_te_out, sc_s, weights, include_drainage=False, use_obs_fallback=True)
    p_beh_out_s, p_beh_out_sn = p_beh_te_s[cut_t:], p_beh_te_sn[cut_t:]
    pol_single = train_d3rlpy_policy(
        "CQL", df_te_in[s_cols].to_numpy(np.float32), df_te_in["action"].to_numpy(np.int64),
        r_te_in, df_te_in[sn_cols].to_numpy(np.float32), df_te_in["terminal"].to_numpy(np.float32),
        3, seed=42, n_steps=n_steps, gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
    )
    ev_single = strip_blocks(evaluate_policy_full(pol_single, df_te_out, fcols, r_te_out, p_beh_out_s, p_beh_out_sn, 3, rep3, scfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42))
    ev_single_log = strip_blocks(evaluate_policy_full(None, df_te_out, fcols, r_te_out, p_beh_out_s, p_beh_out_sn, 3, rep3, scfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42, is_logged_behavior=True))

    df_pruned = df_tr[df_tr["action"] != 2].reset_index(drop=True)
    r_pruned = compute_rewards(df_pruned, scales, weights, include_drainage=False, use_obs_fallback=True)
    pol_pruned = train_d3rlpy_policy(
        "CQL", df_pruned[s_cols].to_numpy(np.float32), df_pruned["action"].to_numpy(np.int64),
        r_pruned, df_pruned[sn_cols].to_numpy(np.float32), df_pruned["terminal"].to_numpy(np.float32),
        3, seed=42, n_steps=n_steps, gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
    )
    ev_pruned = strip_blocks(evaluate_policy_full(pol_pruned, df_te, fcols, r_te, p_beh_te_s, p_beh_te_sn, 3, rep3, scfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42))
    res["exp3b_coverage"] = {
        "single_sector_cql": ev_single,
        "single_sector_logged": ev_single_log,
        "pruned_action_cql": ev_pruned,
        "single_sector_entropy": g2_report["adamo"]["n_actions_3"]["per_sector"][str(test_sector)]["mean_norm_entropy"],
    }

    # --- 2. No-future-rain ablation ---
    fcols_nofr = get_feature_cols("sensor_only", include_future_rain=False)
    pol_nofr = train_d3rlpy_policy(
        "CQL", df_tr[[f"s_{c}" for c in fcols_nofr]].to_numpy(np.float32),
        df_tr["action"].to_numpy(np.int64), r_tr,
        df_tr[[f"sn_{c}" for c in fcols_nofr]].to_numpy(np.float32),
        df_tr["terminal"].to_numpy(np.float32), 3, seed=42, n_steps=n_steps, gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
    )
    res["ablation_no_future_rain"] = strip_blocks(evaluate_policy_full(
        pol_nofr, df_te, fcols_nofr, r_te, p_beh_te_s, p_beh_te_sn, 3, rep3, scfg, phi_dict,
        gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42, full_cols_for_behavior=fcols,
    ))

    # --- 3. 3-hour decision step ablation (gamma = 0.99^3) ---
    df_3h = pd.read_parquet(proc_dir / "transitions_3h_A3.parquet")
    df_3h_tr = df_3h[df_3h["sector"] != test_sector].reset_index(drop=True)
    df_3h_te = df_3h[df_3h["sector"] == test_sector].reset_index(drop=True)
    gamma3 = gamma ** 3
    sc3 = compute_reward_scales(df_3h_tr, use_obs_fallback=True)
    r3_tr = compute_rewards(df_3h_tr, sc3, weights, include_drainage=False, use_obs_fallback=True)
    r3_te = compute_rewards(df_3h_te, sc3, weights, include_drainage=False, use_obs_fallback=True)
    p3_s, p3_sn = cross_fit_behavior_proba(
        df_3h_te[s_cols].to_numpy(float), df_3h_te[sn_cols].to_numpy(float), df_3h_te["action"].to_numpy(int),
        n_actions=3, n_splits=5, seed=42,
    )
    rep_3h = np.array([0.0] + [float(df_3h.loc[df_3h["action"] == k, "irr_min"].median()) for k in [1, 2]])
    pol_3h = train_d3rlpy_policy(
        "CQL", df_3h_tr[s_cols].to_numpy(np.float32), df_3h_tr["action"].to_numpy(np.int64),
        r3_tr, df_3h_tr[sn_cols].to_numpy(np.float32), df_3h_tr["terminal"].to_numpy(np.float32),
        3, seed=42, n_steps=n_steps, gamma=gamma3, alpha=best_alpha, target_update_interval=tgt_int,
    )
    res["ablation_3h_step"] = {
        "cql": strip_blocks(evaluate_policy_full(pol_3h, df_3h_te, fcols, r3_te, p3_s, p3_sn, 3, rep_3h, scfg, phi_dict, gamma=gamma3, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42)),
        "logged": strip_blocks(evaluate_policy_full(None, df_3h_te, fcols, r3_te, p3_s, p3_sn, 3, rep_3h, scfg, phi_dict, gamma=gamma3, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42, is_logged_behavior=True)),
    }

    # --- 4. Binary |A|=2 ablation ---
    df_a2 = pd.read_parquet(proc_dir / "transitions_1h_A2.parquet")
    df_a2_tr = df_a2[df_a2["sector"] != test_sector].reset_index(drop=True)
    df_a2_te = df_a2[df_a2["sector"] == test_sector].reset_index(drop=True)
    sc2 = compute_reward_scales(df_a2_tr, use_obs_fallback=True)
    r2_tr = compute_rewards(df_a2_tr, sc2, weights, include_drainage=False, use_obs_fallback=True)
    r2_te = compute_rewards(df_a2_te, sc2, weights, include_drainage=False, use_obs_fallback=True)
    p2_s, p2_sn = cross_fit_behavior_proba(
        df_a2_te[s_cols].to_numpy(float), df_a2_te[sn_cols].to_numpy(float), df_a2_te["action"].to_numpy(int),
        n_actions=2, n_splits=5, seed=42,
    )
    pol_a2 = train_d3rlpy_policy(
        "CQL", df_a2_tr[s_cols].to_numpy(np.float32), df_a2_tr["action"].to_numpy(np.int64),
        r2_tr, df_a2_tr[sn_cols].to_numpy(np.float32), df_a2_tr["terminal"].to_numpy(np.float32),
        2, seed=42, n_steps=n_steps, gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
    )
    res["ablation_binary_A2"] = {
        "cql": strip_blocks(evaluate_policy_full(pol_a2, df_a2_te, fcols, r2_te, p2_s, p2_sn, 2, rep2, scfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42)),
        "logged": strip_blocks(evaluate_policy_full(None, df_a2_te, fcols, r2_te, p2_s, p2_sn, 2, rep2, scfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42, is_logged_behavior=True)),
    }

    # --- 5. Pareto frontier w1/w3 in {1, 2, 4, 8, 16} ---
    pareto = {}
    for ratio in cfg_dict["mdp"]["pareto_w1_w3_ratios"]:
        w_p = dict(weights)
        w_p["w1_mad"] = float(ratio) * float(weights["w3_water"])
        r_tr_p = compute_rewards(df_tr, scales, w_p, include_drainage=False, use_obs_fallback=True)
        pol_p = train_d3rlpy_policy(
            "CQL", df_tr[s_cols].to_numpy(np.float32), df_tr["action"].to_numpy(np.int64),
            r_tr_p, df_tr[sn_cols].to_numpy(np.float32), df_tr["terminal"].to_numpy(np.float32),
            3, seed=42, n_steps=n_steps, gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int,
        )
        pareto[str(ratio)] = strip_blocks(evaluate_policy_full(pol_p, df_te, fcols, r_te, p_beh_te_s, p_beh_te_sn, 3, rep3, scfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42))
    res["pareto_w1_w3"] = pareto

    print(f"[Ablations Fold S{test_sector}] done", flush=True)
    return res


def run_manzano_external(cfg: dict) -> dict:
    """External validation on Manzano et al. (2023) using flowmeter-verified actions."""
    torch.set_num_threads(4)
    print("=== RUNNING EXTERNAL VALIDATION: MANZANO ET AL. (2023), FLOWMETER |A|=2 ===", flush=True)
    proc_dir = Path(cfg["paths"]["processed_dir"]) / "manzano"
    g1_report = json.loads((Path(cfg["paths"]["results_dir"]) / "gate1_root_zone" / "gate1_report.json").read_text(encoding="utf-8"))
    g2_report = json.loads((Path(cfg["paths"]["results_dir"]) / "gate2_coverage" / "gate2_report.json").read_text(encoding="utf-8"))

    n_actions = 2
    df = pd.read_parquet(proc_dir / "transitions_1h_A2.parquet")
    mcfg = dict(cfg["sites"]["manzano"])
    nz_flow = df.loc[df["irr_min"] > 0, "liters"].sum() / max(df.loc[df["irr_min"] > 0, "irr_min"].sum(), 1.0)
    mcfg["flow_rate_lpm"] = float(nz_flow)
    phi_dict = g1_report["manzano"]["phi_best"]
    rep_min = np.array(g2_report["manzano"]["n_actions_2"]["rep_minutes"], dtype=float)

    fcols = get_feature_cols("sensor_only", include_future_rain=True)
    s_cols = [f"s_{c}" for c in fcols]
    sn_cols = [f"sn_{c}" for c in fcols]
    gamma = float(cfg["mdp"]["gamma"])
    weights = cfg["mdp"]["reward_weights"]
    tau = float(cfg["mdp"]["support_tau"])
    seeds = list(cfg["training"]["seeds"])
    n_steps = int(cfg["training"]["n_steps"])
    tgt_int = int(cfg["training"]["target_update_interval"])
    fqe_steps = int(cfg["training"]["fqe_n_steps"])
    fqe_tau = float(cfg["training"]["fqe_tau"])

    n = len(df)
    c1 = int(n * 0.60)
    c2 = int(n * 0.75)
    df_tr_in = df.iloc[:c1].reset_index(drop=True)
    df_val = df.iloc[c1:c2].reset_index(drop=True)
    df_tr_all = df.iloc[:c2].reset_index(drop=True)
    df_te = df.iloc[c2:].reset_index(drop=True)

    scales = compute_reward_scales(df_tr_in, use_obs_fallback=True)
    r_tr_in = compute_rewards(df_tr_in, scales, weights, include_drainage=False, use_obs_fallback=True)
    r_val = compute_rewards(df_val, scales, weights, include_drainage=False, use_obs_fallback=True)
    r_tr_all = compute_rewards(df_tr_all, scales, weights, include_drainage=False, use_obs_fallback=True)
    r_te = compute_rewards(df_te, scales, weights, include_drainage=False, use_obs_fallback=True)

    _, pred_beh_tr, _ = fit_behavior_policy(
        df_tr_in[s_cols].to_numpy(float), df_tr_in["action"].to_numpy(int),
        df_val[s_cols].to_numpy(float), df_val["action"].to_numpy(int),
        n_actions=n_actions, seed=42,
    )
    p_val_s = pred_beh_tr(df_val[s_cols].to_numpy(float))
    p_val_sn = pred_beh_tr(df_val[sn_cols].to_numpy(float))
    p_te_s, p_te_sn = cross_fit_behavior_proba(
        df_te[s_cols].to_numpy(float), df_te[sn_cols].to_numpy(float), df_te["action"].to_numpy(int),
        n_actions=n_actions, n_splits=5, seed=42,
    )

    alpha_scores = {}
    for alpha in cfg["training"]["cql_alphas"]:
        pol = train_d3rlpy_policy(
            "CQL", df_tr_in[s_cols].to_numpy(np.float32), df_tr_in["action"].to_numpy(np.int64),
            r_tr_in, df_tr_in[sn_cols].to_numpy(np.float32), df_tr_in["terminal"].to_numpy(np.float32),
            n_actions, seed=42, n_steps=n_steps, gamma=gamma, alpha=alpha, target_update_interval=tgt_int,
        )
        ev = evaluate_policy_full(pol, df_val, fcols, r_val, p_val_s, p_val_sn, n_actions, rep_min, mcfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42)
        alpha_scores[str(alpha)] = ev["fqe_reward_h"]
    best_alpha = max(cfg["training"]["cql_alphas"], key=lambda a: alpha_scores[str(a)])

    fao_pol = FAO56RulePolicy(fcols, n_actions=n_actions, rep_minutes=rep_min)
    ev_logged = strip_blocks(evaluate_policy_full(
        None, df_te, fcols, r_te, p_te_s, p_te_sn, n_actions, rep_min, mcfg, phi_dict,
        gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42, is_logged_behavior=True,
    ))
    ev_fao = strip_blocks(evaluate_policy_full(
        fao_pol, df_te, fcols, r_te, p_te_s, p_te_sn, n_actions, rep_min, mcfg, phi_dict,
        gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=42,
    ))

    s_tr = df_tr_all[s_cols].to_numpy(np.float32)
    sn_tr = df_tr_all[sn_cols].to_numpy(np.float32)
    a_tr = df_tr_all["action"].to_numpy(np.int64)
    to_tr = df_tr_all["terminal"].to_numpy(np.float32)

    methods = {k: [] for k in ["Behavior_Cloning", "Offline_DQN", "Discrete_BCQ", "Discrete_IQL", "Discrete_CQL", "Discrete_CQL+Safety"]}
    for seed in seeds:
        pol_bc = train_d3rlpy_policy("BC", s_tr, a_tr, r_tr_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps, gamma=gamma, target_update_interval=tgt_int)
        pol_dqn = train_d3rlpy_policy("DQN", s_tr, a_tr, r_tr_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps, gamma=gamma, target_update_interval=tgt_int)
        pol_bcq = train_d3rlpy_policy("BCQ", s_tr, a_tr, r_tr_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps, gamma=gamma, target_update_interval=tgt_int)
        pol_iql = train_discrete_iql(s_tr, a_tr, r_tr_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps, gamma=gamma)
        pol_cql = train_d3rlpy_policy("CQL", s_tr, a_tr, r_tr_all, sn_tr, to_tr, n_actions, seed=seed, n_steps=n_steps, gamma=gamma, alpha=best_alpha, target_update_interval=tgt_int)
        pol_cql_s = SafetyLayerWrapper(pol_cql, pred_beh_tr, fao_pol, fcols, tau=tau, n_actions=n_actions)

        for name, pol in [
            ("Behavior_Cloning", pol_bc),
            ("Offline_DQN", pol_dqn),
            ("Discrete_BCQ", pol_bcq),
            ("Discrete_IQL", pol_iql),
            ("Discrete_CQL", pol_cql),
            ("Discrete_CQL+Safety", pol_cql_s),
        ]:
            ev = strip_blocks(evaluate_policy_full(pol, df_te, fcols, r_te, p_te_s, p_te_sn, n_actions, rep_min, mcfg, phi_dict, gamma=gamma, tau=tau, fqe_steps=fqe_steps, fqe_tau=fqe_tau, seed=seed))
            ev["seed"] = seed
            methods[name].append(ev)

    empirical_test = {
        "n_test": int(len(df_te)),
        "emp_reward_h": float(np.mean(r_te)),
        "emp_water_L_h": float(df_te["liters"].mean()),
        "emp_below_mad_pct": float(df_te["below_mad_obs_next"].mean() * 100.0),
        "emp_above_fc_pct": float(df_te["above_fc_obs_next"].mean() * 100.0),
        "emp_irr_rate": float((df_te["action"] > 0).mean()),
    }

    def attach_rel(d: dict) -> dict:
        d = dict(d)
        d["water_saving_fqe_pct"] = float(100.0 * (ev_logged["fqe_water_h"] - d["fqe_water_h"]) / max(ev_logged["fqe_water_h"], 1e-6))
        d["water_saving_direct_pct"] = float(100.0 * (ev_logged["direct_water_h"] - d["direct_water_h"]) / max(ev_logged["direct_water_h"], 1e-6))
        d["delta_below_mad_pp"] = float(d["fqe_below_mad_pct"] - ev_logged["fqe_below_mad_pct"])
        return d

    summary = {"Logged_Threshold": attach_rel(ev_logged), "FAO56_ET": attach_rel(ev_fao)}
    for name, recs in methods.items():
        agg_m = {
            k: float(np.nanmean([r[k] for r in recs if r[k] is not None]))
            for k in ["fqe_reward_h", "fqe_water_h", "fqe_below_mad_pct", "fqe_above_fc_pct", "direct_water_h", "ood_action_rate", "irr_action_rate", "wis_reward_h", "wis_ess_mean", "stage1_trigger_rate", "stage2_trigger_rate", "any_trigger_rate"]
        }
        summary[name] = attach_rel(agg_m)

    print(f"Manzano external validation done (alpha*={best_alpha}).", flush=True)
    for k, v in summary.items():
        print(f"  [Manzano] {k:20s} | Rew={v['fqe_reward_h']:+.3f} | WSav={v['water_saving_fqe_pct']:+.1f}% | <MAD={v['fqe_below_mad_pct']:.1f}% ({v['delta_below_mad_pp']:+.1f}pp) | OOD={v['ood_action_rate']*100:.1f}%")

    return {
        "selected_alpha": best_alpha,
        "alpha_val_scores": alpha_scores,
        "empirical_test": empirical_test,
        "summary": summary,
        "per_seed": methods,
    }


def run_phase_ablations(cfg: dict) -> None:
    res_dir = Path(cfg["paths"]["results_dir"]) / "metrics"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    main_folds = json.loads((res_dir / "main_loso_folds.json").read_text(encoding="utf-8"))
    alpha_by_sector = {fr["test_sector"]: fr["selected_alpha"] for fr in main_folds}

    print("=== RUNNING PHASE ABLATIONS (Exp 2, Exp 3b, Ablations, Manzano) ===", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        exp2_folds = list(ex.map(run_exp2_fold, [(z, cfg, alpha_by_sector[z]) for z in [1, 2, 3, 4, 5]]))
    with open(res_dir / "exp2_root_zone.json", "w", encoding="utf-8") as f:
        json.dump(exp2_folds, f, indent=2)

    with ProcessPoolExecutor(max_workers=5) as ex:
        abl_folds = list(ex.map(run_ablation_fold, [(z, cfg, alpha_by_sector[z]) for z in [1, 2, 3, 4, 5]]))
    with open(res_dir / "ablations_loso.json", "w", encoding="utf-8") as f:
        json.dump(abl_folds, f, indent=2)

    manz_res = run_manzano_external(cfg)
    with open(res_dir / "manzano_external.json", "w", encoding="utf-8") as f:
        json.dump(manz_res, f, indent=2)

    print(f"\n=== PHASE ABLATIONS COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["main", "ablations", "all"], default="main")
    args = parser.parse_args()
    cfg = load_config()
    if args.phase in ("main", "all"):
        run_phase_main(cfg)
    if args.phase in ("ablations", "all"):
        run_phase_ablations(cfg)
