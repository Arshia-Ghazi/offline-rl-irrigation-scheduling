"""Stage 2: Lightweight 3-layer bucket root-zone water-balance model (Gate 1).

- 3 layers with depths dz = [dz1, dz2, dz3] (mm)
- Linear gravity drainage above field capacity: q_{i->i+1} = k_i * dz_i * max(0, theta_i - theta_FC)
- Simplified Feddes root water uptake: S_i = beta_i * alpha(theta_i) * (c_kc * ETc)
- Regularized least-squares calibration via Differential Evolution + local refinement
- Chronological 70% train / 30% open-loop validation (Gate 1: RMSE <= 0.03 m3/m3, NSE >= 0.5)
- Top-20 parameter ensemble for uncertainty / sensitivity analysis
- Forward simulation with sensor nudging for state/reward generation
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from src.config import load_config


# Parameter vector phi (10 params):
# 0: theta_fc_vwc     (field capacity, m3/m3)
# 1: theta_wp_vwc     (wilting point, m3/m3)
# 2: k1               (layer 1 gravity drainage coeff, 1/h)
# 3: k2               (layer 2 gravity drainage coeff, 1/h)
# 4: k3               (layer 3 gravity drainage coeff, 1/h)
# 5: beta1            (root share layer 1, normalized with beta2, beta3)
# 6: beta2            (root share layer 2)
# 7: c_kc             (Kc correction multiplier)
# 8: area_wet_m2      (effective wetted area per valve/probe, m2: I_mm = liters / area_wet_m2)
# 9: c_rain           (effective rainfall infiltration fraction [0..1])
PARAM_NAMES = [
    "theta_fc_vwc",
    "theta_wp_vwc",
    "k1",
    "k2",
    "k3",
    "beta1",
    "beta2",
    "c_kc",
    "area_wet_m2",
    "c_rain",
]


def unpack_betas(beta1_raw: float, beta2_raw: float) -> tuple[float, float, float]:
    b1 = max(beta1_raw, 0.05)
    b2 = max(beta2_raw, 0.05)
    b3 = max(1.0 - b1 - b2, 0.05)
    s = b1 + b2 + b3
    return b1 / s, b2 / s, b3 / s


def simulate_root_zone(
    phi: np.ndarray,
    liters: np.ndarray,
    rain_mm: np.ndarray,
    etc_mm: np.ndarray,
    dz_mm: np.ndarray,
    p_fao: float,
    theta_sat_vwc: float,
    theta_init_vwc: float,
    theta_obs_vwc: np.ndarray | None = None,
    nudging_gain: float = 0.0,
) -> dict[str, np.ndarray]:
    """Run 3-layer bucket model forward in time.

    If nudging_gain > 0 and theta_obs_vwc is provided, applies sensor nudging
    to layer 1 at steps where theta_obs_vwc is finite.
    """
    n = len(liters)
    theta_fc = float(phi[0])
    theta_wp = min(float(phi[1]), theta_fc - 0.03)
    k = np.array([phi[2], phi[3], phi[4]], dtype=float)
    b1, b2, b3 = unpack_betas(float(phi[5]), float(phi[6]))
    beta = np.array([b1, b2, b3], dtype=float)
    c_kc = float(phi[7])
    area_wet = max(float(phi[8]), 0.1)
    c_rain = float(phi[9])

    theta_mad = theta_fc - p_fao * (theta_fc - theta_wp)
    denom_feddes = max(theta_mad - theta_wp, 1e-4)

    th = np.zeros((n, 3), dtype=float)
    drain = np.zeros(n, dtype=float)
    uptake = np.zeros(n, dtype=float)
    irr_mm = liters / area_wet

    # Initialize all 3 layers near initial observed moisture (clamped)
    init_v = float(np.clip(theta_init_vwc, theta_wp * 0.5, theta_sat_vwc))
    cur = np.array([init_v, init_v, init_v], dtype=float)

    for t in range(n):
        # Optional sensor nudging on layer 1 before recording state
        if nudging_gain > 0.0 and theta_obs_vwc is not None and np.isfinite(theta_obs_vwc[t]):
            cur[0] = np.clip(cur[0] + nudging_gain * (theta_obs_vwc[t] - cur[0]), 0.01, theta_sat_vwc)

        th[t] = cur

        # Top inflow (mm)
        q_in = irr_mm[t] + c_rain * rain_mm[t]
        tp = c_kc * etc_mm[t]

        nxt = np.empty(3, dtype=float)
        tot_s = 0.0
        for i in range(3):
            # Feddes reduction factor alpha(theta_i)
            alpha_i = min(1.0, max(0.0, (cur[i] - theta_wp) / denom_feddes))
            s_i = beta[i] * alpha_i * tp

            # Linear gravity drainage above FC (capped at excess above FC)
            excess = max(0.0, cur[i] - theta_fc)
            q_out = min(k[i] * dz_mm[i] * excess, excess * dz_mm[i])

            # Water balance update
            new_th = cur[i] + (q_in - q_out - s_i) / dz_mm[i]

            # Saturation overflow routes downward (mass conservation)
            if new_th > theta_sat_vwc:
                overflow_mm = (new_th - theta_sat_vwc) * dz_mm[i]
                q_out += overflow_mm
                new_th = theta_sat_vwc
            elif new_th < 0.01:
                new_th = 0.01

            nxt[i] = new_th
            q_in = q_out
            tot_s += s_i

        drain[t] = q_in  # q_{3->4}: deep drainage below root zone (mm/h)
        uptake[t] = tot_s
        cur = nxt

    theta_rz = th @ beta
    return {
        "theta_1": th[:, 0],
        "theta_2": th[:, 1],
        "theta_3": th[:, 2],
        "theta_rz": theta_rz,
        "drainage_mm": drain,
        "uptake_mm": uptake,
        "irr_mm": irr_mm,
        "theta_fc_vwc": theta_fc,
        "theta_wp_vwc": theta_wp,
        "theta_mad_vwc": theta_mad,
        "betas": beta,
    }


def simulate_root_zone_batch(
    phis: np.ndarray,  # shape (P, 10)
    liters: np.ndarray,
    rain_mm: np.ndarray,
    etc_mm: np.ndarray,
    dz_mm: np.ndarray,
    p_fao: float,
    theta_sat_vwc: float,
    theta_init_vwc: float,
) -> np.ndarray:
    """Vectorized open-loop simulation over P parameter candidates; returns theta_1 of shape (P, N)."""
    P = phis.shape[0]
    n = len(liters)
    theta_fc = phis[:, 0]
    theta_wp = np.minimum(phis[:, 1], theta_fc - 0.03)
    k1, k2, k3 = phis[:, 2], phis[:, 3], phis[:, 4]
    b1 = np.maximum(phis[:, 5], 0.05)
    b2 = np.maximum(phis[:, 6], 0.05)
    b3 = np.maximum(1.0 - b1 - b2, 0.05)
    bsum = b1 + b2 + b3
    b1, b2, b3 = b1 / bsum, b2 / bsum, b3 / bsum
    c_kc = phis[:, 7]
    area_wet = np.maximum(phis[:, 8], 0.1)
    c_rain = phis[:, 9]

    theta_mad = theta_fc - p_fao * (theta_fc - theta_wp)
    inv_denom = 1.0 / np.maximum(theta_mad - theta_wp, 1e-4)
    dz1, dz2, dz3 = float(dz_mm[0]), float(dz_mm[1]), float(dz_mm[2])
    inv_dz1, inv_dz2, inv_dz3 = 1.0 / dz1, 1.0 / dz2, 1.0 / dz3
    inv_area = 1.0 / area_wet

    init_v = np.clip(theta_init_vwc, theta_wp * 0.5, theta_sat_vwc)
    c1 = init_v.copy()
    c2 = init_v.copy()
    c3 = init_v.copy()
    out1 = np.empty((P, n), dtype=float)

    for t in range(n):
        out1[:, t] = c1
        q_in = liters[t] * inv_area + c_rain * rain_mm[t]
        tp = c_kc * etc_mm[t]

        # Layer 1
        a1 = np.clip((c1 - theta_wp) * inv_denom, 0.0, 1.0)
        s1 = b1 * a1 * tp
        ex1 = np.maximum(0.0, c1 - theta_fc)
        q1 = np.minimum(k1 * dz1 * ex1, ex1 * dz1)
        n1 = c1 + (q_in - q1 - s1) * inv_dz1
        ov1 = np.maximum(0.0, n1 - theta_sat_vwc)
        q1 = q1 + ov1 * dz1
        c1 = np.clip(n1, 0.01, theta_sat_vwc)

        # Layer 2
        a2 = np.clip((c2 - theta_wp) * inv_denom, 0.0, 1.0)
        s2 = b2 * a2 * tp
        ex2 = np.maximum(0.0, c2 - theta_fc)
        q2 = np.minimum(k2 * dz2 * ex2, ex2 * dz2)
        n2 = c2 + (q1 - q2 - s2) * inv_dz2
        ov2 = np.maximum(0.0, n2 - theta_sat_vwc)
        q2 = q2 + ov2 * dz2
        c2 = np.clip(n2, 0.01, theta_sat_vwc)

        # Layer 3
        a3 = np.clip((c3 - theta_wp) * inv_denom, 0.0, 1.0)
        s3 = b3 * a3 * tp
        ex3 = np.maximum(0.0, c3 - theta_fc)
        q3 = np.minimum(k3 * dz3 * ex3, ex3 * dz3)
        n3 = c3 + (q2 - q3 - s3) * inv_dz3
        c3 = np.clip(n3, 0.01, theta_sat_vwc)

    return out1


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 2:
        return {"n": int(len(yt)), "rmse": np.nan, "mae": np.nan, "bias": np.nan, "nse": np.nan, "r": np.nan}
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    nse = float(1.0 - ss_res / max(ss_tot, 1e-12))
    r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yt) > 1e-8 and np.std(yp) > 1e-8 else 0.0
    return {"n": int(len(yt)), "rmse": rmse, "mae": mae, "bias": bias, "nse": nse, "r": r}


def build_bounds_and_prior(scfg: dict, liters_total_train: float, etc_total_train: float) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Texture/agronomy-informed parameter bounds and prior phi_0."""
    scale = float(scfg["vwc_scale"]) / 100.0
    fc0 = float(scfg["fc"]) * scale
    wp0 = float(scfg["pwp"]) * scale
    sp = float(scfg["sp"]) * scale

    fc_lo = max(wp0 + 0.04, fc0 - 0.10)
    fc_hi = min(sp, fc0 + 0.08)
    wp_lo = max(0.02, wp0 - 0.08)
    wp_hi = min(fc0 - 0.03, wp0 + 0.06)

    is_potted = "pot" in scfg.get("crop", "")
    c_rain0 = 0.15 if is_potted else 0.70

    # Data-scale-informed wetted area prior: roughly liters_train / max(etc_train, 50mm)
    area_est = max(1.0, liters_total_train / max(etc_total_train, 50.0))
    area_lo = max(0.5, area_est * 0.05)
    area_hi = max(50.0, area_est * 10.0)

    bounds = [
        (fc_lo, fc_hi),          # theta_fc_vwc
        (wp_lo, wp_hi),          # theta_wp_vwc
        (0.0005, 0.35),          # k1 (1/h)
        (0.0005, 0.35),          # k2 (1/h)
        (0.0005, 0.35),          # k3 (1/h)
        (0.25, 0.75),            # beta1
        (0.15, 0.45),            # beta2
        (0.15, 2.50),            # c_kc
        (area_lo, area_hi),      # area_wet_m2
        (0.0, 1.0),              # c_rain
    ]
    phi0 = np.array([
        np.clip(fc0, fc_lo, fc_hi),
        np.clip(wp0, wp_lo, wp_hi),
        0.03,
        0.02,
        0.015,
        0.50,
        0.35,
        1.0,
        np.clip(area_est, area_lo, area_hi),
        c_rain0,
    ], dtype=float)
    return bounds, phi0


def calibrate_sector(
    df: pd.DataFrame,
    scfg: dict,
    g1_cfg: dict,
    label: str,
) -> dict:
    """Calibrate 3-layer model on first 70% of observed season, validate open-loop on last 30%."""
    dz_mm = np.array(scfg["root_depth_cm"], dtype=float) * 10.0
    p_fao = float(scfg["p_fao"])
    scale = float(scfg["vwc_scale"]) / 100.0
    theta_sat = float(scfg["sp"]) * scale

    liters = df["liters"].to_numpy(dtype=float)
    rain_mm = df["rain_mm_h"].to_numpy(dtype=float)
    etc_mm = df["etc_mm_h"].to_numpy(dtype=float)
    theta_obs = df["theta_obs_vwc"].to_numpy(dtype=float)

    # Chronological split based on 70% of observed moisture timestamps
    obs_idx = np.where(np.isfinite(theta_obs))[0]
    split_pos = int(len(obs_idx) * float(g1_cfg["train_frac"]))
    split_t = int(obs_idx[split_pos])

    theta_init_train = float(theta_obs[obs_idx[0]])
    bounds, phi0 = build_bounds_and_prior(
        scfg,
        liters_total_train=float(np.sum(liters[:split_t])),
        etc_total_train=float(np.sum(etc_mm[:split_t])),
    )
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    span = np.maximum(hi - lo, 1e-8)
    reg_lam = float(g1_cfg["reg_lambda"])

    train_obs_mask = np.isfinite(theta_obs[:split_t])
    train_obs_vals = theta_obs[:split_t][train_obs_mask]

    # Track evaluated candidates for top-K ensemble
    eval_history: list[tuple[float, np.ndarray]] = []
    lit_tr = liters[:split_t]
    rain_tr = rain_mm[:split_t]
    etc_tr = etc_mm[:split_t]

    def objective_vec(phi_mat: np.ndarray) -> np.ndarray:
        # scipy passes (D, P) when vectorized=True
        phis = phi_mat.T  # (P, D)
        pred_all = simulate_root_zone_batch(
            phis=phis,
            liters=lit_tr,
            rain_mm=rain_tr,
            etc_mm=etc_tr,
            dz_mm=dz_mm,
            p_fao=p_fao,
            theta_sat_vwc=theta_sat,
            theta_init_vwc=theta_init_train,
        )
        pred_obs = pred_all[:, train_obs_mask]
        mse = np.mean((pred_obs - train_obs_vals[None, :]) ** 2, axis=1)
        reg = reg_lam * np.mean(((phis - phi0[None, :]) / span[None, :]) ** 2, axis=1)
        losses = mse + reg
        # Record best few per generation to keep memory small
        best_idx = np.argsort(losses)[:5]
        for bi in best_idx:
            eval_history.append((float(losses[bi]), phis[bi].copy()))
        return losses

    def objective_single(phi: np.ndarray) -> float:
        return float(objective_vec(phi[:, None])[0])

    de_res = differential_evolution(
        objective_vec,
        bounds=bounds,
        maxiter=int(g1_cfg["de_maxiter"]),
        popsize=int(g1_cfg["de_popsize"]),
        seed=int(g1_cfg["seed"]),
        tol=1e-5,
        polish=False,
        vectorized=True,
        updating="deferred",
    )

    # Local refinement from DE best
    loc_res = minimize(
        objective_single,
        x0=de_res.x,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 150},
    )
    phi_best = loc_res.x if loc_res.fun <= de_res.fun else de_res.x

    # Select top-K diverse parameter sets from DE history (for uncertainty ensemble)
    eval_history.sort(key=lambda x: x[0])
    top_k = int(g1_cfg["ensemble_top_k"])
    ensemble = [phi_best.copy()]
    for _, cand in eval_history:
        if len(ensemble) >= top_k:
            break
        # Require minimum normalized L2 distance so ensemble captures parameter uncertainty
        dists = [float(np.linalg.norm((cand - e) / span)) for e in ensemble]
        if min(dists) > 0.05:
            ensemble.append(cand.copy())
    # If too few diverse candidates, fill with remaining best
    if len(ensemble) < top_k:
        for _, cand in eval_history:
            if len(ensemble) >= top_k:
                break
            ensemble.append(cand.copy())

    # Evaluate FULL open-loop trajectory (no nudging) -> train metrics & 30% validation metrics
    sim_open = simulate_root_zone(
        phi=phi_best,
        liters=liters,
        rain_mm=rain_mm,
        etc_mm=etc_mm,
        dz_mm=dz_mm,
        p_fao=p_fao,
        theta_sat_vwc=theta_sat,
        theta_init_vwc=theta_init_train,
        theta_obs_vwc=None,
        nudging_gain=0.0,
    )
    # Also evaluate open-loop on validation tail initialized from last training observation
    last_train_obs = float(theta_obs[obs_idx[split_pos - 1]])
    sim_val_reinit = simulate_root_zone(
        phi=phi_best,
        liters=liters[split_t:],
        rain_mm=rain_mm[split_t:],
        etc_mm=etc_mm[split_t:],
        dz_mm=dz_mm,
        p_fao=p_fao,
        theta_sat_vwc=theta_sat,
        theta_init_vwc=last_train_obs,
        theta_obs_vwc=None,
        nudging_gain=0.0,
    )

    # Forward simulation WITH nudging (used for state/reward generation)
    sim_nudged = simulate_root_zone(
        phi=phi_best,
        liters=liters,
        rain_mm=rain_mm,
        etc_mm=etc_mm,
        dz_mm=dz_mm,
        p_fao=p_fao,
        theta_sat_vwc=theta_sat,
        theta_init_vwc=theta_init_train,
        theta_obs_vwc=theta_obs,
        nudging_gain=float(g1_cfg["nudging_gain"]),
    )

    m_train_open = compute_metrics(theta_obs[:split_t], sim_open["theta_1"][:split_t])
    m_val_open_cont = compute_metrics(theta_obs[split_t:], sim_open["theta_1"][split_t:])
    m_val_open_reinit = compute_metrics(theta_obs[split_t:], sim_val_reinit["theta_1"])
    m_val_nudged = compute_metrics(theta_obs[split_t:], sim_nudged["theta_1"][split_t:])

    # Rolling 24-hour open-loop forecast validation (no nudging during 24h horizon)
    # Tests short-horizon physical fidelity relevant to Stage-2 safety lookahead
    f24_true, f24_pred = [], []
    val_obs_rel = np.where(np.isfinite(theta_obs[split_t:]))[0]
    for start_rel in val_obs_rel[::24]:
        t0 = split_t + int(start_rel)
        t1 = min(len(liters), t0 + 25)
        if t1 - t0 < 2:
            continue
        sim24 = simulate_root_zone(
            phi=phi_best,
            liters=liters[t0:t1],
            rain_mm=rain_mm[t0:t1],
            etc_mm=etc_mm[t0:t1],
            dz_mm=dz_mm,
            p_fao=p_fao,
            theta_sat_vwc=theta_sat,
            theta_init_vwc=float(theta_obs[t0]),
            theta_obs_vwc=None,
            nudging_gain=0.0,
        )
        # Evaluate at t0+1 .. t1-1 where observations exist
        sub_obs = theta_obs[t0 + 1 : t1]
        sub_pred = sim24["theta_1"][1:]
        m_ok = np.isfinite(sub_obs)
        if np.any(m_ok):
            f24_true.extend(sub_obs[m_ok].tolist())
            f24_pred.extend(sub_pred[m_ok].tolist())
    m_val_24h_open = compute_metrics(np.array(f24_true), np.array(f24_pred))

    rmse_thr = float(g1_cfg["rmse_threshold_vwc"])
    nse_thr = float(g1_cfg["nse_threshold"])
    passed_cont = (m_val_open_cont["rmse"] <= rmse_thr) and (m_val_open_cont["nse"] >= nse_thr)
    passed_reinit = (m_val_open_reinit["rmse"] <= rmse_thr) and (m_val_open_reinit["nse"] >= nse_thr)
    passed_24h = (m_val_24h_open["rmse"] <= rmse_thr) and (m_val_24h_open["nse"] >= nse_thr)

    print(
        f"[{label}] Train open: RMSE={m_train_open['rmse']:.4f}, NSE={m_train_open['nse']:.3f}, r={m_train_open['r']:.3f} | "
        f"Val open (30% tail): RMSE={m_val_open_reinit['rmse']:.4f}, NSE={m_val_open_reinit['nse']:.3f}, r={m_val_open_reinit['r']:.3f} | "
        f"Val 24h open: RMSE={m_val_24h_open['rmse']:.4f}, NSE={m_val_24h_open['nse']:.3f} | "
        f"Val nudged: RMSE={m_val_nudged['rmse']:.4f}, NSE={m_val_nudged['nse']:.3f} | "
        f"Drain={sim_nudged['drainage_mm'].sum():.1f}mm | Gate1(tail/24h)={'PASS' if passed_reinit else 'FAIL'}/{'PASS' if passed_24h else 'FAIL'}",
        flush=True,
    )

    return {
        "label": label,
        "split_t": split_t,
        "split_ts": str(df["ts"].iloc[split_t]),
        "phi_best": {k: float(v) for k, v in zip(PARAM_NAMES, phi_best)},
        "ensemble_phi": [p.tolist() for p in ensemble],
        "metrics_train_open": m_train_open,
        "metrics_val_open_continuous": m_val_open_cont,
        "metrics_val_open_reinit": m_val_open_reinit,
        "metrics_val_24h_open": m_val_24h_open,
        "metrics_val_nudged": m_val_nudged,
        "gate1_pass_continuous": bool(passed_cont),
        "gate1_pass_reinit": bool(passed_reinit),
        "gate1_pass_24h": bool(passed_24h),
        "total_drainage_mm_nudged": float(sim_nudged["drainage_mm"].sum()),
        "total_irr_mm_calibrated": float(sim_nudged["irr_mm"].sum()),
        "sim_nudged": sim_nudged,
        "sim_open": sim_open,
    }


def run_gate1(cfg: dict) -> dict:
    proc_dir = Path(cfg["paths"]["processed_dir"])
    res_dir = Path(cfg["paths"]["results_dir"]) / "gate1_root_zone"
    res_dir.mkdir(parents=True, exist_ok=True)
    g1_cfg = cfg["root_zone_gate1"]

    report = {"adamo": {}, "manzano": {}}

    print("=== GATE 1: 3-LAYER ROOT-ZONE MODEL CALIBRATION & VALIDATION ===")
    for z_int, scfg in cfg["sites"]["adamo"]["sectors"].items():
        z = int(z_int)
        df = pd.read_parquet(proc_dir / "adamo" / f"sector_{z}_hourly.parquet")
        res = calibrate_sector(df, scfg, g1_cfg, label=f"Adamo S{z} ({scfg['label']})")

        # Attach nudged & open-loop root-zone outputs to hourly table and save
        scale_inv = 100.0 / float(scfg["vwc_scale"])
        sim = res["sim_nudged"]
        df["theta1_vwc"] = sim["theta_1"]
        df["theta2_vwc"] = sim["theta_2"]
        df["theta3_vwc"] = sim["theta_3"]
        df["theta_rz_vwc"] = sim["theta_rz"]
        df["theta1_pct"] = sim["theta_1"] * scale_inv
        df["theta2_pct"] = sim["theta_2"] * scale_inv
        df["theta3_pct"] = sim["theta_3"] * scale_inv
        df["theta_rz_pct"] = sim["theta_rz"] * scale_inv
        df["drainage_mm_h"] = sim["drainage_mm"]
        # Strictly causal past-24h drainage (t-24 .. t-1, NEVER including current step t!)
        df["drainage_past_24h_mm"] = df["drainage_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
        df["irr_mm_h"] = sim["irr_mm"]
        df["theta1_open_vwc"] = res["sim_open"]["theta_1"]
        df.to_parquet(proc_dir / "adamo" / f"sector_{z}_with_rz.parquet", index=False)

        # Save ensemble parameters separately
        np.save(res_dir / f"adamo_s{z}_ensemble.npy", np.array(res["ensemble_phi"], dtype=float))
        report["adamo"][str(z)] = {k: v for k, v in res.items() if k not in ("sim_nudged", "sim_open", "ensemble_phi")}

    # Manzano secondary dataset
    mcfg = cfg["sites"]["manzano"]
    df_m = pd.read_parquet(proc_dir / "manzano" / "manzano_hourly.parquet")
    res_m = calibrate_sector(df_m, mcfg, g1_cfg, label="Manzano (Strawberry)")
    scale_inv_m = 100.0 / float(mcfg["vwc_scale"])
    sim_m = res_m["sim_nudged"]
    df_m["theta1_vwc"] = sim_m["theta_1"]
    df_m["theta2_vwc"] = sim_m["theta_2"]
    df_m["theta3_vwc"] = sim_m["theta_3"]
    df_m["theta_rz_vwc"] = sim_m["theta_rz"]
    df_m["theta1_pct"] = sim_m["theta_1"] * scale_inv_m
    df_m["theta2_pct"] = sim_m["theta_2"] * scale_inv_m
    df_m["theta3_pct"] = sim_m["theta_3"] * scale_inv_m
    df_m["theta_rz_pct"] = sim_m["theta_rz"] * scale_inv_m
    df_m["drainage_mm_h"] = sim_m["drainage_mm"]
    # Strictly causal past-24h drainage (t-24 .. t-1, NEVER including current step t!)
    df_m["drainage_past_24h_mm"] = df_m["drainage_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
    df_m["irr_mm_h"] = sim_m["irr_mm"]
    df_m["theta1_open_vwc"] = res_m["sim_open"]["theta_1"]
    df_m.to_parquet(proc_dir / "manzano" / "manzano_with_rz.parquet", index=False)
    np.save(res_dir / "manzano_ensemble.npy", np.array(res_m["ensemble_phi"], dtype=float))
    report["manzano"] = {k: v for k, v in res_m.items() if k not in ("sim_nudged", "sim_open", "ensemble_phi")}

    with open(res_dir / "gate1_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Gate 1 report to {res_dir / 'gate1_report.json'}")
    return report


if __name__ == "__main__":
    cfg = load_config()
    run_gate1(cfg)
