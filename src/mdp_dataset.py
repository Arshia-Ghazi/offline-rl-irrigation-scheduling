"""Stage 3: MDP dataset builder, behavior policy estimation, and Action Coverage (Gate 2).

- Builds hourly transitions (s_t, a_t, r_t, s_{t+1}) strictly within contiguous segments (no transitions across sensor gaps)
- Feature groups aligned with Table 5 (supports Exp 2 state ablations & no-future-rain ablation)
- Data-driven discrete action spaces (4-action quantile bins and binary) evaluated for coverage
- Normalized 4-term physical reward (below MAD, above FC, water applied, deep drainage)
- Calibrated LightGBM behavior policy pi_beta(a|s) with Gate 2 coverage diagnostics:
  (1) Mean normalized entropy of pi_beta
  (2) Fraction of states with pi_beta(a|s) > tau for each action
  (3) Moisture spread (SD, IQR) at irrigation onset
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import KFold
from sklearn.metrics import log_loss, brier_score_loss

from src.config import load_config


# Ordered state feature groups
SENSOR_BASE_COLS = [
    "theta_s_norm",        # (sm - PWP) / (FC - PWP)
    "theta_s_to_mad",      # (sm - MADP) / (FC - PWP)
    "theta_s_delta_6h",    # 6h normalized moisture change
    "ec_norm",             # scaled EC
    "et0_mm_h",
    "et0_past_24h",
    "etc_mm_h",
    "etc_past_24h",
    "rain_past_24h",
    "hour_sin",
    "hour_cos",
    "days_since_start_norm",
    "hours_since_irr_norm",
    "irr_min_past_24h_norm",
]
FUTURE_RAIN_COLS = ["rain_next_24h"]
LAYER_COLS = ["theta1_norm", "theta2_norm", "theta3_norm"]
DRAINAGE_COLS = ["drainage_past_24h_mm"]

FULL_STATE_COLS = SENSOR_BASE_COLS + FUTURE_RAIN_COLS + LAYER_COLS + DRAINAGE_COLS


def get_feature_cols(mode: str = "full", include_future_rain: bool = True) -> list[str]:
    """Select state feature subset for main pipeline and Experiment 2 / ablations."""
    cols = list(SENSOR_BASE_COLS)
    if include_future_rain:
        cols += FUTURE_RAIN_COLS
    if mode == "sensor_only":
        return cols
    elif mode == "sensor_layers":
        return cols + LAYER_COLS
    elif mode == "full":
        return cols + LAYER_COLS + DRAINAGE_COLS
    else:
        raise ValueError(f"Unknown feature mode: {mode}")


def discretize_actions(irr_min: np.ndarray, n_actions: int = 4, edges: list[float] | None = None) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Map hourly irrigation duration (minutes, 0..60) to discrete action IDs.

    Returns: (action_ids, bin_edges, representative_minutes_per_action)
    """
    irr = np.asarray(irr_min, dtype=float)
    if n_actions == 2:
        act = (irr > 0.0).astype(int)
        nz = irr[irr > 0.0]
        rep = np.array([0.0, float(np.median(nz)) if len(nz) > 0 else 30.0])
        return act, [0.0], rep

    if edges is None:
        nz = irr[irr > 0.0]
        qs = np.linspace(0.0, 1.0, n_actions)[1:-1]
        edges = [0.0] + [float(np.quantile(nz, q)) for q in qs]
        # Ensure strictly increasing edges
        clean_edges = [0.0]
        for e in edges[1:]:
            if e > clean_edges[-1] + 1.0:
                clean_edges.append(round(e, 1))
        edges = clean_edges

    act = np.zeros(len(irr), dtype=int)
    for k in range(1, len(edges)):
        if k < len(edges) - 1:
            mask = (irr > edges[k - 1]) & (irr <= edges[k])
        else:
            mask = irr > edges[k - 1]
        act[mask] = k
    # If len(edges) == n_actions - 1, top bin is > edges[-1]
    if len(edges) == n_actions - 1:
        act = np.zeros(len(irr), dtype=int)
        for k in range(1, n_actions):
            lo = edges[k - 1]
            if k < n_actions - 1:
                hi = edges[k]
                mask = (irr > lo) & (irr <= hi)
            else:
                mask = irr > lo
            act[mask] = k

    rep = np.zeros(n_actions, dtype=float)
    for k in range(1, n_actions):
        vals = irr[act == k]
        rep[k] = float(np.median(vals)) if len(vals) > 0 else float(edges[min(k, len(edges) - 1)])
    return act, edges, rep


def add_mdp_features(df: pd.DataFrame, scfg: dict) -> pd.DataFrame:
    """Add normalized state features and physical target indicators to a sector dataframe."""
    d = df.copy()
    pwp = float(scfg["pwp"])
    madp = float(scfg["madp"])
    fc = float(scfg["fc"])
    aw = max(fc - pwp, 1.0)
    scale = float(scfg["vwc_scale"]) / 100.0

    # Normalized sensor & root-zone layers relative to sector [PWP, FC] frame
    d["theta_s_norm"] = (d["sm_obs_interp"] - pwp) / aw
    d["theta_s_to_mad"] = (d["sm_obs_interp"] - madp) / aw
    d["theta_s_delta_6h"] = d["sm_delta_6h"] / aw

    d["theta1_norm"] = (d["theta1_pct"] - pwp) / aw
    d["theta2_norm"] = (d["theta2_pct"] - pwp) / aw
    d["theta3_norm"] = (d["theta3_pct"] - pwp) / aw
    d["theta_rz_norm"] = (d["theta_rz_pct"] - pwp) / aw

    d["ec_norm"] = d["ec_filled"] / 1000.0
    hour = pd.to_datetime(d["ts"]).dt.hour.to_numpy(dtype=float)
    d["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    d["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    d["days_since_start_norm"] = d["days_since_start"] / 180.0
    d["hours_since_irr_norm"] = d["hours_since_irr"] / 168.0
    d["irr_min_past_24h_norm"] = d["irr_min_past_24h"] / 60.0

    # Physical quantities used in reward & component-wise evaluation
    # Use agronomic MADP & FC (converted to VWC) for consistent physical evaluation across sectors
    mad_vwc = madp * scale
    fc_vwc = fc * scale
    d["mad_deficit_rz"] = np.maximum(0.0, mad_vwc - d["theta_rz_vwc"])
    d["fc_excess_rz"] = np.maximum(0.0, d["theta_rz_vwc"] - fc_vwc)
    d["below_mad_rz"] = (d["theta_rz_vwc"] < mad_vwc).astype(float)
    d["above_fc_rz"] = (d["theta_rz_vwc"] > fc_vwc).astype(float)

    # Also track sensor-based MAD/FC (used when evaluating sensor-only fallback or diagnostics)
    d["mad_deficit_obs"] = np.maximum(0.0, mad_vwc - d["theta_interp_vwc"])
    d["fc_excess_obs"] = np.maximum(0.0, d["theta_interp_vwc"] - fc_vwc)
    d["below_mad_obs"] = (d["theta_interp_vwc"] < mad_vwc).astype(float)
    d["above_fc_obs"] = (d["theta_interp_vwc"] > fc_vwc).astype(float)

    return d


def build_transitions_df(
    df: pd.DataFrame,
    step_hours: int = 1,
    n_actions: int = 4,
    action_edges: list[float] | None = None,
) -> tuple[pd.DataFrame, list[float], np.ndarray]:
    """Build valid (s_t, a_t, s_{t+1}, physical_outcomes) transition table without crossing gaps."""
    d = df.reset_index(drop=True)
    if step_hours > 1:
        # Aggregate into step_hours blocks (for 3-hour decision step ablation)
        d = d.copy()
        d["block"] = np.arange(len(d)) // step_hours
        agg = {c: "first" for c in FULL_STATE_COLS if c in d.columns}
        agg.update({
            "ts": "first",
            "sector": "first",
            "segment_id": "first",
            "sm_obs_interp": "first",
            "theta_interp_vwc": "first",
            "theta_rz_vwc": "last",
            "theta_rz_pct": "last",
            "irr_min": "sum",
            "liters": "sum",
            "irr_mm_h": "sum",
            "drainage_mm_h": "sum",
            "mad_deficit_rz": "mean",
            "fc_excess_rz": "mean",
            "below_mad_rz": "mean",
            "above_fc_rz": "mean",
            "mad_deficit_obs": "mean",
            "fc_excess_obs": "mean",
            "below_mad_obs": "mean",
            "above_fc_obs": "mean",
            "ec_filled": "mean",
            "et0_mm_h": "sum",
            "etc_mm_h": "sum",
            "rain_mm_h": "sum",
            "days_since_start": "first",
        })
        # Only keep blocks where all hours belong to the same valid segment
        seg_min = d.groupby("block")["segment_id"].min()
        seg_max = d.groupby("block")["segment_id"].max()
        valid_blocks = (seg_min >= 0) & (seg_min == seg_max)
        d = d.groupby("block").agg(agg).reset_index(drop=True)
        d.loc[~valid_blocks.to_numpy(), "segment_id"] = -1

    irr_vals = d["irr_min"].to_numpy(dtype=float)
    actions, edges, rep_min = discretize_actions(irr_vals, n_actions=n_actions, edges=action_edges)
    d["action"] = actions

    # Valid transition from t to t+1 iff both belong to the same valid segment_id >= 0
    seg = d["segment_id"].to_numpy()
    valid_t = (seg[:-1] >= 0) & (seg[:-1] == seg[1:])
    idx_t = np.where(valid_t)[0]

    rows = pd.DataFrame({
        "sector": d["sector"].to_numpy()[idx_t],
        "ts": d["ts"].to_numpy()[idx_t],
        "ts_next": d["ts"].to_numpy()[idx_t + 1],
        "row_idx": idx_t,
        "segment_id": seg[idx_t],
        "action": actions[idx_t],
        "irr_min": irr_vals[idx_t],
        "liters": d["liters"].to_numpy()[idx_t],
        "water_mm": d["irr_mm_h"].to_numpy()[idx_t],
        "drainage_mm": d["drainage_mm_h"].to_numpy()[idx_t],
        # Next-step outcomes (r_t evaluates theta_{rz, t+1})
        "mad_deficit_next": d["mad_deficit_rz"].to_numpy()[idx_t + 1],
        "fc_excess_next": d["fc_excess_rz"].to_numpy()[idx_t + 1],
        "below_mad_next": d["below_mad_rz"].to_numpy()[idx_t + 1],
        "above_fc_next": d["above_fc_rz"].to_numpy()[idx_t + 1],
        "mad_deficit_obs_next": d["mad_deficit_obs"].to_numpy()[idx_t + 1],
        "fc_excess_obs_next": d["fc_excess_obs"].to_numpy()[idx_t + 1],
        "below_mad_obs_next": d["below_mad_obs"].to_numpy()[idx_t + 1],
        "above_fc_obs_next": d["above_fc_obs"].to_numpy()[idx_t + 1],
        "sm_curr_pct": d["sm_obs_interp"].to_numpy()[idx_t],
        "ec_curr": d["ec_filled"].to_numpy()[idx_t],
        "ec_next": d["ec_filled"].to_numpy()[idx_t + 1],
        "terminal": ((idx_t + 1 == len(d) - 1) | (seg[idx_t + 1] != np.append(seg[1:], -1)[idx_t + 1])).astype(int),
    })

    for col in FULL_STATE_COLS:
        rows[f"s_{col}"] = d[col].to_numpy(dtype=float)[idx_t]
        rows[f"sn_{col}"] = d[col].to_numpy(dtype=float)[idx_t + 1]

    return rows, edges, rep_min


def compute_reward_scales(train_df: pd.DataFrame, use_obs_fallback: bool = False) -> dict[str, float]:
    """Compute positive-mean normalization scales strictly on training split.

    Under Gate 1 fallback (use_obs_fallback=True), water is measured directly
    in observed liters. Under root-zone mode (Experiment 2, use_obs_fallback=False),
    water uses calibrated depth water_mm.
    """
    mad_col = "mad_deficit_obs_next" if use_obs_fallback else "mad_deficit_next"
    fc_col = "fc_excess_obs_next" if use_obs_fallback else "fc_excess_next"
    water_col = "liters" if use_obs_fallback else "water_mm"

    def pos_scale(arr: np.ndarray, default: float = 1.0) -> float:
        pos = arr[arr > 1e-8]
        return float(np.mean(pos)) if len(pos) >= 5 else default

    return {
        "scale_mad": pos_scale(train_df[mad_col].to_numpy(dtype=float), 0.03),
        "scale_fc": pos_scale(train_df[fc_col].to_numpy(dtype=float), 0.03),
        "scale_water": pos_scale(train_df[water_col].to_numpy(dtype=float), 30.0 if use_obs_fallback else 5.0),
        "scale_drain": pos_scale(train_df["drainage_mm"].to_numpy(dtype=float), 1.0),
    }


def compute_rewards(
    df: pd.DataFrame,
    scales: dict[str, float],
    weights: dict[str, float],
    include_drainage: bool = True,
    use_obs_fallback: bool = False,
) -> np.ndarray:
    mad_col = "mad_deficit_obs_next" if use_obs_fallback else "mad_deficit_next"
    fc_col = "fc_excess_obs_next" if use_obs_fallback else "fc_excess_next"
    water_col = "liters" if use_obs_fallback else "water_mm"
    r = (
        -float(weights["w1_mad"]) * (df[mad_col].to_numpy(dtype=float) / scales["scale_mad"])
        - float(weights["w2_fc"]) * (df[fc_col].to_numpy(dtype=float) / scales["scale_fc"])
        - float(weights["w3_water"]) * (df[water_col].to_numpy(dtype=float) / scales["scale_water"])
    )
    if include_drainage:
        r = r - float(weights["w4_drainage"]) * (df["drainage_mm"].to_numpy(dtype=float) / scales["scale_drain"])
    return r.astype(np.float32)


def fit_behavior_policy(
    X_train: np.ndarray,
    a_train: np.ndarray,
    X_cal: np.ndarray,
    a_cal: np.ndarray,
    n_actions: int,
    seed: int = 42,
):
    """Fit and Platt-calibrate LightGBM behavior policy pi_beta(a|s) using sklearn FrozenEstimator."""
    base = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )
    base.fit(X_train, a_train)

    # Use FrozenEstimator(base) Platt calibration when all trained classes appear in X_cal
    # with >= 3 samples; otherwise fall back to 1-parameter temperature scaling minimizing validation NLL.
    present_cal = np.unique(a_cal)
    min_cnt = int(min(np.bincount(a_cal)[present_cal])) if len(present_cal) > 0 else 0
    if np.array_equal(present_cal, base.classes_) and len(present_cal) >= 2 and min_cnt >= 3:
        cal = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        cal.fit(X_cal, a_cal)

        def predict_proba_full(X: np.ndarray) -> np.ndarray:
            p_raw = cal.predict_proba(X)
            classes = cal.classes_
            p = np.full((len(X), n_actions), 1e-4, dtype=float)
            for j, cls in enumerate(classes):
                p[:, int(cls)] = np.clip(p_raw[:, j], 1e-4, 1.0)
            p /= p.sum(axis=1, keepdims=True)
            return p

        return cal, predict_proba_full, True
    else:
        # Temperature scaling on log-probabilities minimizing NLL on X_cal
        from scipy.optimize import minimize_scalar

        def raw_full(X: np.ndarray) -> np.ndarray:
            p_raw = base.predict_proba(X)
            p = np.full((len(X), n_actions), 1e-6, dtype=float)
            for j, cls in enumerate(base.classes_):
                p[:, int(cls)] = np.clip(p_raw[:, j], 1e-6, 1.0)
            p /= p.sum(axis=1, keepdims=True)
            return p

        logits_cal = np.log(raw_full(X_cal))

        def nll(temp: float) -> float:
            scaled = logits_cal / temp
            scaled -= scaled.max(axis=1, keepdims=True)
            ep = np.exp(scaled)
            pr = ep / ep.sum(axis=1, keepdims=True)
            return float(-np.mean(np.log(np.clip(pr[np.arange(len(a_cal)), a_cal], 1e-8, 1.0))))

        res_t = minimize_scalar(nll, bounds=(0.25, 10.0), method="bounded")
        best_temp = float(res_t.x)

        def predict_proba_full(X: np.ndarray) -> np.ndarray:
            lg = np.log(raw_full(X)) / best_temp
            lg -= lg.max(axis=1, keepdims=True)
            ep = np.exp(lg)
            p = np.clip(ep / ep.sum(axis=1, keepdims=True), 1e-4, 1.0)
            p /= p.sum(axis=1, keepdims=True)
            return p

        return base, predict_proba_full, True


def cross_fit_behavior_proba(
    X: np.ndarray,
    X_next: np.ndarray,
    actions: np.ndarray,
    n_actions: int,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Blocked chronological K-fold cross-fitting of Platt-calibrated pi_beta(a|s)
    so OPE behavior probabilities on df_eval are strictly out-of-sample."""
    n = len(X)
    p_s = np.zeros((n, n_actions), dtype=float)
    p_sn = np.zeros((n, n_actions), dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=False)
    for tr_idx, ev_idx in kf.split(X):
        # Hold out last 20% of tr_idx for Platt calibration
        cut = max(10, int(len(tr_idx) * 0.8))
        fit_i, cal_i = tr_idx[:cut], tr_idx[cut:]
        _, pred_fn, _ = fit_behavior_policy(
            X[fit_i], actions[fit_i], X[cal_i], actions[cal_i], n_actions=n_actions, seed=seed
        )
        p_s[ev_idx] = pred_fn(X[ev_idx])
        p_sn[ev_idx] = pred_fn(X_next[ev_idx])
    return p_s, p_sn


def compute_coverage_metrics(
    probs: np.ndarray,
    actions: np.ndarray,
    sm_curr_pct: np.ndarray,
    tau: float = 0.05,
) -> dict:
    """Compute Gate 2 coverage diagnostics."""
    n, n_actions = probs.shape
    p = np.clip(probs, 1e-12, 1.0)
    ent = -np.sum(p * np.log(p), axis=1) / np.log(n_actions)
    mean_norm_ent = float(np.mean(ent))
    # Also entropy conditioned on states where irrigation is plausible (p(a>0) > tau)
    irr_prob = 1.0 - p[:, 0]
    active_mask = irr_prob > tau
    active_ent = float(np.mean(ent[active_mask])) if np.any(active_mask) else 0.0

    support_per_action = {str(a): float(np.mean(probs[:, a] > tau)) for a in range(n_actions)}
    multi_action_frac = float(np.mean(np.sum(probs > tau, axis=1) >= 2))

    # Moisture spread at irrigation onset vs non-irrigation
    irr_sm = sm_curr_pct[actions > 0]
    no_irr_sm = sm_curr_pct[actions == 0]
    irr_sd = float(np.std(irr_sm)) if len(irr_sm) > 1 else 0.0
    irr_iqr = float(np.percentile(irr_sm, 75) - np.percentile(irr_sm, 25)) if len(irr_sm) > 1 else 0.0

    # Calibration diagnostics (log-loss & multiclass Brier)
    y_oh = np.eye(n_actions)[actions]
    ll = float(log_loss(actions, probs, labels=list(range(n_actions))))
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))

    return {
        "n_states": int(n),
        "n_actions": int(n_actions),
        "action_counts": {str(a): int(np.sum(actions == a)) for a in range(n_actions)},
        "action_fracs": {str(a): float(np.mean(actions == a)) for a in range(n_actions)},
        "mean_norm_entropy": mean_norm_ent,
        "active_region_norm_entropy": active_ent,
        "active_region_frac": float(np.mean(active_mask)),
        "support_frac_gt_tau": support_per_action,
        "multi_action_support_frac": multi_action_frac,
        "irr_onset_sm_mean": float(np.mean(irr_sm)) if len(irr_sm) > 0 else np.nan,
        "irr_onset_sm_sd": irr_sd,
        "irr_onset_sm_iqr": irr_iqr,
        "no_irr_sm_mean": float(np.mean(no_irr_sm)) if len(no_irr_sm) > 0 else np.nan,
        "behavior_log_loss": ll,
        "behavior_brier": brier,
    }


def count_windows(df_trans: pd.DataFrame, window_len: int = 24) -> int:
    """Count non-overlapping contiguous trajectory windows of length window_len."""
    total = 0
    for (_, seg_id), grp in df_trans.groupby(["sector", "segment_id"]):
        if seg_id < 0:
            continue
        # Ensure consecutive row_idx
        idx = grp["row_idx"].to_numpy()
        breaks = np.where(np.diff(idx) != 1)[0] + 1
        runs = np.split(idx, breaks)
        for r in runs:
            total += len(r) // window_len
    return int(total)


def run_gate2(cfg: dict) -> dict:
    proc_dir = Path(cfg["paths"]["processed_dir"])
    res_dir = Path(cfg["paths"]["results_dir"]) / "gate2_coverage"
    res_dir.mkdir(parents=True, exist_ok=True)
    tau = float(cfg["mdp"]["support_tau"])
    val_frac = float(cfg["training"]["val_tail_frac"])

    print("=== GATE 2: MDP BUILD & ACTION COVERAGE DIAGNOSTICS ===")
    adamo_dfs = {}
    for z_int, scfg in cfg["sites"]["adamo"]["sectors"].items():
        z = int(z_int)
        df = pd.read_parquet(proc_dir / "adamo" / f"sector_{z}_with_rz.parquet")
        adamo_dfs[z] = add_mdp_features(df, scfg)

    # Pooled irrigation duration distribution across all 5 sectors to define shared action bins
    all_irr_nz = np.concatenate([
        d.loc[(d["segment_id"] >= 0) & (d["irr_min"] > 0), "irr_min"].to_numpy()
        for d in adamo_dfs.values()
    ])
    print(f"Adamo pooled non-zero irrigation hours: n={len(all_irr_nz)}, "
          f"quantiles [25%, 50%, 75%] = [{np.quantile(all_irr_nz, 0.25):.1f}, "
          f"{np.quantile(all_irr_nz, 0.50):.1f}, {np.quantile(all_irr_nz, 0.75):.1f}] min")

    report = {"adamo": {}, "manzano": {}}
    s_cols = [f"s_{c}" for c in FULL_STATE_COLS]

    for n_act in [4, 3, 2]:
        # Compute shared edges from pooled data (for n_act=4: 0, <=18, <=45, >45 etc.)
        _, shared_edges, _ = discretize_actions(all_irr_nz, n_actions=n_act)
        trans_list = []
        per_sector_cov = {}
        for z, d in adamo_dfs.items():
            tr, _, rep = build_transitions_df(d, step_hours=1, n_actions=n_act, action_edges=shared_edges)
            trans_list.append(tr)

            # Single-sector behavior policy (first 80% train, last 20% eval)
            n_tr = int(len(tr) * (1.0 - val_frac))
            X_tr = tr[s_cols].iloc[:n_tr].to_numpy(dtype=float)
            a_tr = tr["action"].iloc[:n_tr].to_numpy(dtype=int)
            X_ev = tr[s_cols].iloc[n_tr:].to_numpy(dtype=float)
            a_ev = tr["action"].iloc[n_tr:].to_numpy(dtype=int)
            _, pred_fn, _ = fit_behavior_policy(X_tr, a_tr, X_ev, a_ev, n_actions=n_act)
            probs_ev = pred_fn(X_ev)
            cov = compute_coverage_metrics(probs_ev, a_ev, tr["sm_curr_pct"].iloc[n_tr:].to_numpy(), tau=tau)
            cov["windows_24h"] = count_windows(tr, 24)
            per_sector_cov[str(z)] = cov

        pooled_tr = pd.concat(trans_list, ignore_index=True)
        # Pooled 80/20 per-sector chronological split
        tr_parts, ev_parts = [], []
        for z, grp in pooled_tr.groupby("sector"):
            cut = int(len(grp) * (1.0 - val_frac))
            tr_parts.append(grp.iloc[:cut])
            ev_parts.append(grp.iloc[cut:])
        df_tr = pd.concat(tr_parts, ignore_index=True)
        df_ev = pd.concat(ev_parts, ignore_index=True)

        _, pred_fn_pool, cal_ok = fit_behavior_policy(
            df_tr[s_cols].to_numpy(dtype=float),
            df_tr["action"].to_numpy(dtype=int),
            df_ev[s_cols].to_numpy(dtype=float),
            df_ev["action"].to_numpy(dtype=int),
            n_actions=n_act,
        )
        probs_pool = pred_fn_pool(df_ev[s_cols].to_numpy(dtype=float))
        cov_pool = compute_coverage_metrics(
            probs_pool, df_ev["action"].to_numpy(dtype=int), df_ev["sm_curr_pct"].to_numpy(), tau=tau
        )
        cov_pool["windows_24h_total"] = count_windows(pooled_tr, 24)
        cov_pool["edges_min"] = shared_edges
        cov_pool["calibrated"] = cal_ok

        # Representative action durations
        rep_all = [0.0] + [
            float(pooled_tr.loc[pooled_tr["action"] == k, "irr_min"].median())
            if (pooled_tr["action"] == k).any() else 0.0
            for k in range(1, n_act)
        ]
        cov_pool["rep_minutes"] = rep_all

        report["adamo"][f"n_actions_{n_act}"] = {
            "pooled": cov_pool,
            "per_sector": per_sector_cov,
        }
        print(
            f"  [Adamo |A|={n_act}, edges={shared_edges}, rep={np.round(rep_all,1).tolist()}] "
            f"N={len(pooled_tr)}, 24h_win={cov_pool['windows_24h_total']}, "
            f"H_norm={cov_pool['mean_norm_entropy']:.3f} (active={cov_pool['active_region_norm_entropy']:.3f}), "
            f"multi_act={cov_pool['multi_action_support_frac']:.1%}, "
            f"support>{tau}={ {k: round(v, 3) for k, v in cov_pool['support_frac_gt_tau'].items()} }, "
            f"Brier={cov_pool['behavior_brier']:.4f}"
        )

        # Save transitions parquet for n_actions = 4 and 3 and 2
        pooled_tr.to_parquet(proc_dir / "adamo" / f"transitions_1h_A{n_act}.parquet", index=False)

    # Also build 3-hour transitions for ablation (using n_actions=3 and 4)
    for n_act in [3, 4]:
        tr3_list = []
        all_irr3 = []
        for z, d in adamo_dfs.items():
            tmp, _, _ = build_transitions_df(d, step_hours=3, n_actions=2)
            all_irr3.append(tmp.loc[tmp["irr_min"] > 0, "irr_min"].to_numpy())
        all_irr3 = np.concatenate(all_irr3)
        _, edges3, _ = discretize_actions(all_irr3, n_actions=n_act)
        for z, d in adamo_dfs.items():
            tr3, _, _ = build_transitions_df(d, step_hours=3, n_actions=n_act, action_edges=edges3)
            tr3_list.append(tr3)
        pd.concat(tr3_list, ignore_index=True).to_parquet(
            proc_dir / "adamo" / f"transitions_3h_A{n_act}.parquet", index=False
        )

    # Manzano secondary dataset
    df_m = pd.read_parquet(proc_dir / "manzano" / "manzano_with_rz.parquet")
    df_m = add_mdp_features(df_m, cfg["sites"]["manzano"])
    for n_act in [3, 2]:
        tr_m, edges_m, rep_m = build_transitions_df(df_m, step_hours=1, n_actions=n_act)
        cut = int(len(tr_m) * (1.0 - val_frac))
        _, pred_m, cal_m = fit_behavior_policy(
            tr_m[s_cols].iloc[:cut].to_numpy(dtype=float),
            tr_m["action"].iloc[:cut].to_numpy(dtype=int),
            tr_m[s_cols].iloc[cut:].to_numpy(dtype=float),
            tr_m["action"].iloc[cut:].to_numpy(dtype=int),
            n_actions=n_act,
        )
        probs_m = pred_m(tr_m[s_cols].iloc[cut:].to_numpy(dtype=float))
        cov_m = compute_coverage_metrics(
            probs_m, tr_m["action"].iloc[cut:].to_numpy(dtype=int), tr_m["sm_curr_pct"].iloc[cut:].to_numpy(), tau=tau
        )
        cov_m["windows_24h"] = count_windows(tr_m, 24)
        cov_m["edges_min"] = edges_m
        cov_m["rep_minutes"] = rep_m.tolist()
        report["manzano"][f"n_actions_{n_act}"] = cov_m
        tr_m.to_parquet(proc_dir / "manzano" / f"transitions_1h_A{n_act}.parquet", index=False)
        print(
            f"  [Manzano |A|={n_act}, edges={edges_m}, rep={np.round(rep_m,1).tolist()}] "
            f"N={len(tr_m)}, 24h_win={cov_m['windows_24h']}, "
            f"H_norm={cov_m['mean_norm_entropy']:.3f} (active={cov_m['active_region_norm_entropy']:.3f}), "
            f"multi_act={cov_m['multi_action_support_frac']:.1%}, Brier={cov_m['behavior_brier']:.4f}"
        )

    with open(res_dir / "gate2_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Gate 2 report to {res_dir / 'gate2_report.json'}")
    return report


if __name__ == "__main__":
    cfg = load_config()
    run_gate2(cfg)
