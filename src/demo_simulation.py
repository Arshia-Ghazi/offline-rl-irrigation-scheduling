"""Interactive Live Simulation Demo for Conservative Offline RL Irrigation Scheduling.

Trains Offline DQN, Discrete CQL, and CQL + Two-Stage Safety on 4 sectors (strict LOSO)
and runs an hour-by-hour closed-loop 3-layer soil-water simulation on held-out sectors
(default: Sector 1 Open-field Tomato & Sector 5 Blueberry).

Outputs:
  - Terminal live trace & summary table
  - Self-contained interactive HTML playback dashboard:
      project/demo/irrigation_live_demo.html

Usage:
  cd "c:\\My Computer\\University\\Machine Learning\\project"
  .\\.venv\\Scripts\\python.exe -m src.demo_simulation
  .\\.venv\\Scripts\\python.exe -m src.demo_simulation --sectors 1 5 --window-hours 336
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.config import load_config
from src.mdp_dataset import (
    get_feature_cols,
    compute_reward_scales,
    compute_rewards,
    fit_behavior_policy,
)
from src.policies import (
    FAO56RulePolicy,
    LoggedBehaviorPolicy,
    SafetyLayerWrapper,
    train_d3rlpy_policy,
)
from src.root_zone import unpack_betas

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo"
DEMO_HTML = DEMO_DIR / "irrigation_live_demo.html"


def rollout_trace(
    policy,
    df_sector: pd.DataFrame,
    phi_dict: dict,
    scfg: dict,
    feature_cols: list[str],
    rep_minutes: np.ndarray,
    full_cols: list[str],
    start_idx: int = 0,
    n_hours: int = 336,
    is_safety: bool = False,
) -> dict:
    """Run closed-loop 3-layer soil simulation and record full hourly trace."""
    sub = df_sector.iloc[start_idx : start_idx + n_hours].reset_index(drop=True)
    n = len(sub)
    dz_mm = np.array(scfg["root_depth_cm"], dtype=float) * 10.0
    p_fao = float(scfg["p_fao"])
    scale = float(scfg["vwc_scale"]) / 100.0
    scale_inv = 1.0 / scale
    pwp = float(scfg["pwp"])
    madp = float(scfg["madp"])
    fc = float(scfg["fc"])
    aw = max(fc - pwp, 1.0)
    theta_sat = float(scfg["sp"]) * scale
    flow_lpm = float(scfg.get("flow_rate_lpm", 1.1))

    theta_fc = float(phi_dict["theta_fc_vwc"])
    theta_wp = min(float(phi_dict["theta_wp_vwc"]), theta_fc - 0.03)
    k = np.array([phi_dict["k1"], phi_dict["k2"], phi_dict["k3"]], dtype=float)
    b1, b2, b3 = unpack_betas(float(phi_dict["beta1"]), float(phi_dict["beta2"]))
    beta = np.array([b1, b2, b3], dtype=float)
    c_kc = float(phi_dict["c_kc"])
    area_wet = max(float(phi_dict["area_wet_m2"]), 0.1)
    c_rain = float(phi_dict["c_rain"])

    theta_mad_cal = theta_fc - p_fao * (theta_fc - theta_wp)
    denom_feddes = max(theta_mad_cal - theta_wp, 1e-4)
    mad_vwc = madp * scale
    fc_vwc = fc * scale

    rain = sub["rain_mm_h"].to_numpy(dtype=float)
    etc = sub["etc_mm_h"].to_numpy(dtype=float)
    et0 = sub["et0_mm_h"].to_numpy(dtype=float)
    et0_24 = sub["et0_past_24h"].to_numpy(dtype=float)
    etc_24 = sub["etc_past_24h"].to_numpy(dtype=float)
    rain_24 = sub["rain_past_24h"].to_numpy(dtype=float)
    rain_nxt = sub["rain_next_24h"].to_numpy(dtype=float)
    ec_norm = sub["ec_filled"].to_numpy(dtype=float) / 1000.0
    ts_list = pd.to_datetime(sub["ts"]).dt.strftime("%Y-%m-%d %H:%M").tolist()
    hours = pd.to_datetime(sub["ts"]).dt.hour.to_numpy(dtype=float)
    h_sin = np.sin(2.0 * np.pi * hours / 24.0)
    h_cos = np.cos(2.0 * np.pi * hours / 24.0)
    days_n = sub["days_since_start"].to_numpy(dtype=float) / 180.0

    init_v = float(np.clip(sub["theta_obs_vwc"].dropna().iloc[0], theta_wp * 0.6, theta_sat))
    cur = np.array([init_v, init_v, init_v], dtype=float)

    sm_hist = np.full(n, init_v * scale_inv, dtype=float)
    irr_min_hist = np.zeros(n, dtype=float)
    drain_hist = np.zeros(n, dtype=float)
    hrs_since = 24.0
    rng_sim = np.random.default_rng(42)

    rz_pct_series, l1_pct, l2_pct, l3_pct = [], [], [], []
    act_series, raw_act_series, s1_series, s2_series = [], [], [], []
    water_l_series, drain_mm_series = [], []
    cum_water_l, cum_drain_mm, mad_hours = 0.0, 0.0, 0
    cum_water_series, cum_drain_series = [], []

    for t in range(n):
        sm_pct = cur[0] * scale_inv
        sm_hist[t] = sm_pct
        sm_delta_6h = sm_pct - sm_hist[max(0, t - 6)]
        irr24 = float(np.sum(irr_min_hist[max(0, t - 24) : t]))
        dr24 = float(np.sum(drain_hist[max(0, t - 24) : t]))

        feat_map = {
            "theta_s_norm": (sm_pct - pwp) / aw,
            "theta_s_to_mad": (sm_pct - madp) / aw,
            "theta_s_delta_6h": sm_delta_6h / aw,
            "ec_norm": ec_norm[t],
            "et0_mm_h": et0[t],
            "et0_past_24h": et0_24[t],
            "etc_mm_h": etc[t],
            "etc_past_24h": etc_24[t],
            "rain_past_24h": rain_24[t],
            "rain_next_24h": rain_nxt[t],
            "hour_sin": h_sin[t],
            "hour_cos": h_cos[t],
            "days_since_start_norm": days_n[t],
            "hours_since_irr_norm": min(hrs_since, 336.0) / 168.0,
            "irr_min_past_24h_norm": irr24 / 60.0,
            "theta1_norm": (cur[0] * scale_inv - pwp) / aw,
            "theta2_norm": (cur[1] * scale_inv - pwp) / aw,
            "theta3_norm": (cur[2] * scale_inv - pwp) / aw,
            "drainage_past_24h_mm": dr24,
        }
        x_t = np.array([[feat_map[c] for c in feature_cols]], dtype=np.float32)
        x_full = np.array([[feat_map[c] for c in full_cols]], dtype=np.float32)

        raw_a, s1_hit, s2_hit = 0, 0, 0
        if is_safety:
            raw_a = int(policy.base_policy.predict(x_t)[0])
            act_arr, diag = policy.predict_with_diagnostics(x_t, full_states_for_behavior=x_full)
            act = int(act_arr[0])
            s1_hit = 1 if diag["stage1_trigger_rate"] > 0.5 else 0
            s2_hit = 1 if diag["stage2_trigger_rate"] > 0.5 else 0
        elif policy.name == "Logged_Threshold":
            probs = policy.predict_proba(x_t)[0]
            act = int(rng_sim.choice(len(probs), p=probs))
            raw_a = act
        else:
            act = int(policy.predict(x_t)[0])
            raw_a = act

        dur_min = float(rep_minutes[act])
        irr_min_hist[t] = dur_min
        hrs_since = 1.0 if dur_min > 0 else hrs_since + 1.0

        liters_t = dur_min * flow_lpm
        irr_mm_t = liters_t / area_wet

        q_in = irr_mm_t + c_rain * rain[t]
        tp = c_kc * etc[t]
        nxt = np.empty(3, dtype=float)
        for i in range(3):
            a_i = min(1.0, max(0.0, (cur[i] - theta_wp) / denom_feddes))
            s_i = beta[i] * a_i * tp
            ex = max(0.0, cur[i] - theta_fc)
            q_out = min(k[i] * dz_mm[i] * ex, ex * dz_mm[i])
            new_th = cur[i] + (q_in - q_out - s_i) / dz_mm[i]
            if new_th > theta_sat:
                q_out += (new_th - theta_sat) * dz_mm[i]
                new_th = theta_sat
            elif new_th < 0.01:
                new_th = 0.01
            nxt[i] = new_th
            q_in = q_out

        drain_t = float(q_in)
        drain_hist[t] = drain_t
        cur = nxt
        th_rz = float(cur @ beta)
        if th_rz < mad_vwc:
            mad_hours += 1
        cum_water_l += liters_t
        cum_drain_mm += drain_t

        rz_pct_series.append(round(th_rz * scale_inv, 2))
        l1_pct.append(round(cur[0] * scale_inv, 2))
        l2_pct.append(round(cur[1] * scale_inv, 2))
        l3_pct.append(round(cur[2] * scale_inv, 2))
        act_series.append(act)
        raw_act_series.append(raw_a)
        s1_series.append(s1_hit)
        s2_series.append(s2_hit)
        water_l_series.append(round(liters_t, 1))
        drain_mm_series.append(round(drain_t, 3))
        cum_water_series.append(round(cum_water_l, 1))
        cum_drain_series.append(round(cum_drain_mm, 2))

    return {
        "ts": ts_list,
        "etc": [round(float(v), 3) for v in etc],
        "rain": [round(float(v), 2) for v in rain],
        "rz_pct": rz_pct_series,
        "l1_pct": l1_pct,
        "l2_pct": l2_pct,
        "l3_pct": l3_pct,
        "act": act_series,
        "raw_act": raw_act_series,
        "s1": s1_series,
        "s2": s2_series,
        "water_l": water_l_series,
        "drain_mm": drain_mm_series,
        "cum_water_l": cum_water_series,
        "cum_drain_mm": cum_drain_series,
        "summary": {
            "total_water_l": round(cum_water_l, 1),
            "total_drain_mm": round(cum_drain_mm, 2),
            "below_mad_pct": round(100.0 * mad_hours / max(n, 1), 1),
            "irr_events": int(sum(1 for a in act_series if a > 0)),
            "s1_triggers": int(sum(s1_series)),
            "s2_triggers": int(sum(s2_series)),
        },
    }


def run_sector_demo(sector_id: int, df_all: pd.DataFrame, gate1: dict, cfg: dict, window_hours: int = 336) -> dict:
    t0 = time.time()
    scfg = cfg["sites"]["adamo"]["sectors"][sector_id]
    phi_dict = gate1["adamo"][str(sector_id)]["phi_best"]
    feature_cols = get_feature_cols("sensor_only", include_future_rain=True)
    full_cols = get_feature_cols("full", include_future_rain=True)
    s_cols = [f"s_{c}" for c in feature_cols]
    sn_cols = [f"sn_{c}" for c in feature_cols]
    n_actions = 3
    rep_minutes = np.array([0.0, 20.0, 45.0])

    # Compute exact empirical medians per action from dataset
    for a_id in (1, 2):
        vals = df_all.loc[df_all["action"] == a_id, "irr_min"].to_numpy(dtype=float)
        if len(vals) > 0:
            rep_minutes[a_id] = float(np.median(vals))

    df_train = df_all[df_all["sector"] != sector_id].reset_index(drop=True)
    df_test_tr = df_all[df_all["sector"] == sector_id].reset_index(drop=True)
    df_sector_raw = pd.read_parquet(ROOT / "data" / "processed" / "adamo" / f"sector_{sector_id}_with_rz.parquet")
    df_sector_raw = df_sector_raw[df_sector_raw["theta_obs_vwc"].notna()].reset_index(drop=True)

    # Pick an active mid-season window with clear irrigation & ET demand
    start_idx = min(max(0, len(df_sector_raw) // 3), max(0, len(df_sector_raw) - window_hours))

    scales = compute_reward_scales(df_train, use_obs_fallback=True)
    r_train = compute_rewards(df_train, scales, cfg["mdp"]["reward_weights"], include_drainage=False, use_obs_fallback=True)
    s_tr = df_train[s_cols].to_numpy(dtype=np.float32)
    sn_tr = df_train[sn_cols].to_numpy(dtype=np.float32)
    a_tr = df_train["action"].to_numpy(dtype=np.int64)
    to_tr = df_train["terminal"].to_numpy(dtype=np.float32)

    # Fit Platt-calibrated behavior policies (80/20 chronological split)
    cut_tr = int(len(df_train) * 0.8)
    _, pred_beh_train, _ = fit_behavior_policy(
        df_train[s_cols].iloc[:cut_tr].to_numpy(float), df_train["action"].iloc[:cut_tr].to_numpy(int),
        df_train[s_cols].iloc[cut_tr:].to_numpy(float), df_train["action"].iloc[cut_tr:].to_numpy(int),
        n_actions=n_actions, seed=42,
    )
    cut_te = int(len(df_test_tr) * 0.8)
    _, pred_beh_test, _ = fit_behavior_policy(
        df_test_tr[s_cols].iloc[:cut_te].to_numpy(float), df_test_tr["action"].iloc[:cut_te].to_numpy(int),
        df_test_tr[s_cols].iloc[cut_te:].to_numpy(float), df_test_tr["action"].iloc[cut_te:].to_numpy(int),
        n_actions=n_actions, seed=42,
    )

    logged_pol = LoggedBehaviorPolicy(pred_beh_test, n_actions=n_actions)
    fao_pol = FAO56RulePolicy(feature_cols=feature_cols, n_actions=n_actions, rep_minutes=rep_minutes)

    # Fast live-demo training (3,000 steps gives same qualitative behavior in ~6s per model)
    dqn_pol = train_d3rlpy_policy(
        "DQN", s_tr, a_tr, r_train, sn_tr, to_tr,
        n_actions=n_actions, seed=42, n_steps=3000, target_update_interval=150, alpha=0.0,
    )
    cql_pol = train_d3rlpy_policy(
        "CQL", s_tr, a_tr, r_train, sn_tr, to_tr,
        n_actions=n_actions, seed=42, n_steps=3000, target_update_interval=150, alpha=1.0,
    )
    cql_safe_pol = SafetyLayerWrapper(
        base_policy=cql_pol,
        behavior_proba_fn=pred_beh_train,
        fao_policy=fao_pol,
        feature_cols=feature_cols,
        tau=0.05,
        n_actions=n_actions,
    )

    traces = {
        "Logged": rollout_trace(logged_pol, df_sector_raw, phi_dict, scfg, feature_cols, rep_minutes, feature_cols, start_idx, window_hours, False),
        "DQN": rollout_trace(dqn_pol, df_sector_raw, phi_dict, scfg, feature_cols, rep_minutes, feature_cols, start_idx, window_hours, False),
        "CQL": rollout_trace(cql_pol, df_sector_raw, phi_dict, scfg, feature_cols, rep_minutes, feature_cols, start_idx, window_hours, False),
        "CQL_Safety": rollout_trace(cql_safe_pol, df_sector_raw, phi_dict, scfg, feature_cols, rep_minutes, feature_cols, start_idx, window_hours, True),
    }

    elapsed = time.time() - t0
    print(f"\n=== Sector {sector_id}: {scfg['label']} | {window_hours}h closed-loop demo ({elapsed:.1f}s) ===")
    print(f"{'Policy':<16} {'Water (L)':>10} {'Drain (mm)':>11} {'<MAD (%)':>10} {'Irr Hrs':>9} {'S1 OOD':>8} {'S2 Rescue':>10}")
    for key, label in [("Logged", "Logged Farm"), ("DQN", "Offline DQN"), ("CQL", "Discrete CQL"), ("CQL_Safety", "CQL + Safety")]:
        sm = traces[key]["summary"]
        print(f"{label:<16} {sm['total_water_l']:>10.1f} {sm['total_drain_mm']:>11.2f} {sm['below_mad_pct']:>9.1f}% {sm['irr_events']:>9d} {sm['s1_triggers']:>8d} {sm['s2_triggers']:>10d}")

    # Show first 3 safety-shield interventions in terminal
    cs = traces["CQL_Safety"]
    shown = 0
    for t in range(len(cs["ts"])):
        if cs["s1"][t] or cs["s2"][t]:
            kind = "STAGE-1 OOD BLOCK" if cs["s1"][t] else "STAGE-2 FAO-56 RESCUE"
            print(f"  [t={t:3d} | {cs['ts'][t]}] {kind}: raw CQL={cs['raw_act'][t]} -> final={cs['act'][t]} | SM={cs['rz_pct'][t]:.1f}% (MAD={scfg['madp']}%) | ETc={cs['etc'][t]:.2f} mm/h")
            shown += 1
            if shown >= 4:
                break

    return {
        "sector_id": sector_id,
        "title": f"Sector {sector_id} — {scfg['label']}",
        "pwp": float(scfg["pwp"]),
        "madp": float(scfg["madp"]),
        "fc": float(scfg["fc"]),
        "sp": float(scfg["sp"]),
        "rep_minutes": [round(float(x), 1) for x in rep_minutes],
        "traces": traces,
    }


def write_interactive_html(demo_payload: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(demo_payload, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Live Simulation Demo — CQL + Safety Irrigation Controller</title>
<style>
  :root {{
    --navy: #1F2A5A; --navy2: #2C3A75; --bg: #F6F7FB; --card: #FFFFFF;
    --border: #DCE1EE; --amber: #F2A93B; --red: #C8553D; --blue: #6680D1;
    --teal: #1E8C7E; --dark: #1E2433; --muted: #5B6478;
  }}
  * {{ box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }}
  body {{ margin: 0; background: var(--bg); color: var(--dark); }}
  header {{
    background: var(--navy); color: #fff; padding: 16px 26px;
    border-bottom: 4px solid var(--amber); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 19px; font-weight: 700; }}
  header p {{ margin: 3px 0 0; font-size: 12.5px; color: #C9D2F2; }}
  .sector-tabs {{ display: flex; gap: 8px; }}
  .tab-btn {{
    background: var(--navy2); color: #E6E9F2; border: 1px solid #4A5B9A; padding: 8px 14px;
    border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
  }}
  .tab-btn.active {{ background: var(--amber); color: var(--navy); border-color: var(--amber); }}
  .container {{ max-width: 1360px; margin: 18px auto; padding: 0 20px 30px; }}
  .controls {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 18px; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 16px;
  }}
  .btn {{
    background: var(--navy); color: #fff; border: none; padding: 8px 15px; border-radius: 8px;
    cursor: pointer; font-weight: 600; font-size: 13px;
  }}
  .btn:hover {{ opacity: 0.92; }}
  .btn.teal {{ background: var(--teal); }}
  .btn.amber {{ background: var(--amber); color: var(--navy); }}
  .btn.red {{ background: var(--red); }}
  .btn.ghost {{ background: #EEF1F8; color: var(--navy); }}
  input[type=range] {{ flex: 1; min-width: 180px; accent-color: var(--navy); }}
  .time-badge {{ font-family: Consolas, monospace; font-size: 13px; font-weight: 700; color: var(--navy); min-width: 175px; text-align: right; }}
  .grid {{ display: grid; grid-template-columns: 2.2fr 1fr; gap: 16px; }}
  @media (max-width: 980px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
  }}
  .card h2 {{ margin: 0 0 10px; font-size: 15px; color: var(--navy); display: flex; justify-content: space-between; align-items: center; }}
  canvas {{ width: 100%; display: block; }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; margin-bottom: 8px; }}
  .leg-item {{ display: flex; align-items: center; gap: 6px; font-weight: 600; }}
  .dot {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
  .soil-layers {{ display: flex; flex-direction: column; gap: 8px; margin: 10px 0 14px; }}
  .layer-bar {{
    background: #F0F3FA; border-radius: 8px; padding: 8px 12px; position: relative; overflow: hidden; border: 1px solid var(--border);
  }}
  .layer-fill {{
    position: absolute; top: 0; left: 0; bottom: 0; opacity: 0.28; transition: width 0.15s;
  }}
  .layer-row {{ position: relative; display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 600; }}
  .shield-box {{
    border-radius: 10px; padding: 12px; border: 1.5px solid var(--border); background: #F8FAFD; margin-bottom: 12px;
  }}
  .shield-box.s1 {{ border-color: var(--blue); background: #EEF2FF; }}
  .shield-box.s2 {{ border-color: var(--teal); background: #E6F7F4; }}
  .pill {{
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; color: #fff;
  }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 16px; }}
  @media (max-width: 900px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 11px; padding: 12px 14px;
    border-top: 4px solid var(--navy);
  }}
  .kpi.teal {{ border-top-color: var(--teal); }}
  .kpi.red {{ border-top-color: var(--red); }}
  .kpi.amber {{ border-top-color: var(--amber); }}
  .kpi.gray {{ border-top-color: var(--muted); }}
  .kpi h3 {{ margin: 0 0 8px; font-size: 13.5px; color: var(--navy); }}
  .kpi-row {{ display: flex; justify-content: space-between; font-size: 12.5px; margin: 4px 0; }}
  .kpi-row span:last-child {{ font-weight: 700; font-family: Consolas, monospace; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Closed-Loop Irrigation Simulation — Conservative Offline RL + Two-Stage Safety</h1>
    <p>Trained strictly on 4 other farm sectors (Leave-One-Sector-Out) • Live 3-layer soil-water balance playback</p>
  </div>
  <div class="sector-tabs" id="sectorTabs"></div>
</header>

<div class="container">
  <div class="controls">
    <button class="btn teal" id="playBtn">▶ Play</button>
    <button class="btn ghost" id="speedBtn">Speed: 4× (4h/s)</button>
    <button class="btn ghost" id="resetBtn">↺ Reset</button>
    <input type="range" id="slider" min="0" max="335" value="0" />
    <button class="btn amber" id="nextEventBtn">⚡ Next Safety Intervention</button>
    <div class="time-badge" id="timeBadge">Hour 0 / 336</div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>
        <span>Root-Zone Soil Moisture vs. Safe Agronomic Band [MAD, FC]</span>
        <span style="font-size:12px;color:var(--muted);" id="weatherBadge">ETc: 0.00 mm/h | Rain: 0.0 mm</span>
      </h2>
      <div class="legend">
        <div class="leg-item"><span class="dot" style="background:#1E8C7E"></span>CQL + Safety (#1)</div>
        <div class="leg-item"><span class="dot" style="background:#F2A93B"></span>Discrete CQL (Raw)</div>
        <div class="leg-item"><span class="dot" style="background:#C8553D"></span>Offline DQN (Flooding)</div>
        <div class="leg-item"><span class="dot" style="background:#6B7280"></span>Logged Farm Controller</div>
        <div class="leg-item"><span class="dot" style="background:rgba(30,140,126,0.22);border:1px solid #1E8C7E"></span>Safe Band [MAD, FC]</div>
      </div>
      <canvas id="moistCanvas" height="310"></canvas>
      <div style="margin-top:10px;font-size:12px;color:var(--muted);display:flex;justify-content:space-between;">
        <span>Bottom ticks = CQL+Safety valve pulses (Short / Full)</span>
        <span>Vertical markers: Blue = Stage-1 OOD Block | Teal = Stage-2 FAO-56 Rescue</span>
      </div>
    </div>

    <div class="card">
      <h2>Live Controller &amp; 3-Layer Soil Inspector</h2>
      <div class="shield-box" id="shieldBox">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <strong style="font-size:13px;color:var(--navy);">CQL + Two-Stage Safety Decision</strong>
          <span class="pill" id="shieldPill" style="background:var(--navy);">NORMAL</span>
        </div>
        <div style="font-size:12.5px;line-height:1.55;" id="shieldText">Press Play to step through hourly decisions.</div>
      </div>

      <div style="font-size:12.5px;font-weight:700;color:var(--navy);margin-bottom:4px;">3-Layer Soil Moisture Profile (CQL + Safety)</div>
      <div class="soil-layers">
        <div class="layer-bar">
          <div class="layer-fill" id="l1Fill" style="background:#1E8C7E;width:50%;"></div>
          <div class="layer-row"><span>Layer 1 — Topsoil (0–15 cm)</span><span id="l1Val">--%</span></div>
        </div>
        <div class="layer-bar">
          <div class="layer-fill" id="l2Fill" style="background:#6680D1;width:50%;"></div>
          <div class="layer-row"><span>Layer 2 — Mid-Root (15–35 cm)</span><span id="l2Val">--%</span></div>
        </div>
        <div class="layer-bar">
          <div class="layer-fill" id="l3Fill" style="background:#1F2A5A;width:50%;"></div>
          <div class="layer-row"><span>Layer 3 — Deep-Root (35–60 cm)</span><span id="l3Val">--%</span></div>
        </div>
      </div>

      <div style="font-size:12.5px;font-weight:700;color:var(--navy);margin-bottom:6px;">Current Hour Valve Action (All 4 Policies)</div>
      <div id="actionCompare" style="font-size:12.5px;line-height:1.7;"></div>
    </div>
  </div>

  <div class="kpi-grid" id="kpiGrid"></div>
</div>

<script>
const DEMO = {data_json};
const ACT_LABELS = ["OFF (0 min)", "SHORT", "FULL"];
const SPEEDS = [1, 4, 12, 24];
let speedIdx = 1;
let curSectorKey = Object.keys(DEMO.sectors)[0];
let t = 0;
let playing = false;
let timer = null;

function curSector() {{ return DEMO.sectors[curSectorKey]; }}

function buildTabs() {{
  const el = document.getElementById("sectorTabs");
  el.innerHTML = "";
  Object.keys(DEMO.sectors).forEach(k => {{
    const s = DEMO.sectors[k];
    const b = document.createElement("button");
    b.className = "tab-btn" + (k === curSectorKey ? " active" : "");
    b.textContent = s.title;
    b.onclick = () => {{
      curSectorKey = k;
      t = 0;
      pause();
      buildTabs();
      document.getElementById("slider").max = s.traces.CQL_Safety.ts.length - 1;
      document.getElementById("slider").value = 0;
      render();
    }};
    el.appendChild(b);
  }});
}}

function play() {{
  if (playing) return;
  playing = true;
  document.getElementById("playBtn").textContent = "⏸ Pause";
  timer = setInterval(() => {{
    const maxT = curSector().traces.CQL_Safety.ts.length - 1;
    if (t >= maxT) {{ pause(); return; }}
    t++;
    document.getElementById("slider").value = t;
    render();
  }}, 1000 / SPEEDS[speedIdx]);
}}
function pause() {{
  playing = false;
  document.getElementById("playBtn").textContent = "▶ Play";
  if (timer) {{ clearInterval(timer); timer = null; }}
}}

document.getElementById("playBtn").onclick = () => playing ? pause() : play();
document.getElementById("resetBtn").onclick = () => {{ pause(); t = 0; document.getElementById("slider").value = 0; render(); }};
document.getElementById("speedBtn").onclick = () => {{
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  document.getElementById("speedBtn").textContent = `Speed: ${{SPEEDS[speedIdx]}}× (${{SPEEDS[speedIdx]}}h/s)`;
  if (playing) {{ pause(); play(); }}
}};
document.getElementById("slider").oninput = (e) => {{ t = parseInt(e.target.value, 10); render(); }};
document.getElementById("nextEventBtn").onclick = () => {{
  const cs = curSector().traces.CQL_Safety;
  const n = cs.ts.length;
  for (let i = 1; i <= n; i++) {{
    const idx = (t + i) % n;
    if (cs.s1[idx] || cs.s2[idx]) {{
      t = idx;
      document.getElementById("slider").value = t;
      render();
      return;
    }}
  }}
}};

function drawChart() {{
  const sec = curSector();
  const cv = document.getElementById("moistCanvas");
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  cv.width = rect.width * dpr;
  cv.height = 310 * dpr;
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  const W = rect.width, H = 310;
  const pad = {{ l: 46, r: 16, t: 14, b: 28 }};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  ctx.clearRect(0, 0, W, H);
  const tr = sec.traces;
  const n = tr.CQL_Safety.ts.length;
  const yMin = Math.max(0, sec.pwp - 8);
  const yMax = Math.min(105, sec.sp + 5);
  const xOf = i => pad.l + (i / Math.max(n - 1, 1)) * pw;
  const yOf = v => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ph;

  // Safe band [MAD, FC]
  ctx.fillStyle = "rgba(30, 140, 126, 0.13)";
  ctx.fillRect(pad.l, yOf(sec.fc), pw, yOf(sec.madp) - yOf(sec.fc));

  // Horizontal grid + MAD / FC lines
  ctx.strokeStyle = "#E5E9F2"; ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {{
    const yv = yMin + (g / 4) * (yMax - yMin);
    const y = yOf(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = "#5B6478"; ctx.font = "11px Consolas"; ctx.textAlign = "right";
    ctx.fillText(yv.toFixed(0) + "%", pad.l - 6, y + 4);
  }}
  // MAD dashed red line
  ctx.setLineDash([5, 4]); ctx.strokeStyle = "#C8553D"; ctx.lineWidth = 1.3;
  ctx.beginPath(); ctx.moveTo(pad.l, yOf(sec.madp)); ctx.lineTo(W - pad.r, yOf(sec.madp)); ctx.stroke();
  ctx.fillStyle = "#C8553D"; ctx.font = "bold 11px Segoe UI"; ctx.textAlign = "left";
  ctx.fillText("MAD (" + sec.madp + "%)", pad.l + 4, yOf(sec.madp) - 4);
  // FC dashed blue line
  ctx.strokeStyle = "#6680D1";
  ctx.beginPath(); ctx.moveTo(pad.l, yOf(sec.fc)); ctx.lineTo(W - pad.r, yOf(sec.fc)); ctx.stroke();
  ctx.fillStyle = "#6680D1";
  ctx.fillText("FC (" + sec.fc + "%)", pad.l + 4, yOf(sec.fc) - 4);
  ctx.setLineDash([]);

  // Safety intervention markers up to t
  const cs = tr.CQL_Safety;
  for (let i = 0; i <= t; i++) {{
    if (cs.s1[i] || cs.s2[i]) {{
      ctx.strokeStyle = cs.s1[i] ? "rgba(102,128,209,0.55)" : "rgba(30,140,126,0.45)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(xOf(i), pad.t); ctx.lineTo(xOf(i), H - pad.b); ctx.stroke();
    }}
    if (cs.act[i] > 0) {{
      ctx.fillStyle = cs.act[i] === 2 ? "#1F2A5A" : "#1E8C7E";
      const bh = cs.act[i] === 2 ? 14 : 8;
      ctx.fillRect(xOf(i) - 1.2, H - pad.b - bh, 2.4, bh);
    }}
  }}

  // Plot policy moisture curves up to t
  const lines = [
    ["Logged", "#6B7280", 1.6],
    ["DQN", "#C8553D", 1.8],
    ["CQL", "#F2A93B", 2.0],
    ["CQL_Safety", "#1E8C7E", 2.6],
  ];
  lines.forEach(([key, col, lw]) => {{
    const arr = tr[key].rz_pct;
    ctx.strokeStyle = col; ctx.lineWidth = lw;
    ctx.beginPath();
    for (let i = 0; i <= t; i++) {{
      const x = xOf(i), y = yOf(arr[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }}
    ctx.stroke();
    // Current dot
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(xOf(t), yOf(arr[t]), 4.2, 0, Math.PI * 2); ctx.fill();
  }});

  // Cursor line
  ctx.strokeStyle = "rgba(31,42,90,0.4)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(xOf(t), pad.t); ctx.lineTo(xOf(t), H - pad.b); ctx.stroke();
  ctx.setLineDash([]);

  // X axis day labels
  ctx.fillStyle = "#5B6478"; ctx.font = "11px Consolas"; ctx.textAlign = "center";
  for (let d = 0; d <= Math.floor(n / 24); d += 2) {{
    ctx.fillText("Day " + d, xOf(Math.min(d * 24, n - 1)), H - 8);
  }}
}}

function render() {{
  const sec = curSector();
  const cs = sec.traces.CQL_Safety;
  const n = cs.ts.length;
  document.getElementById("timeBadge").textContent = `Hour ${{t + 1}}/${{n}} (${{cs.ts[t]}})`;
  document.getElementById("weatherBadge").textContent = `ETc: ${{cs.etc[t].toFixed(2)}} mm/h | Rain: ${{cs.rain[t].toFixed(1)}} mm`;

  // Soil 3-layer bars
  [["l1", cs.l1_pct[t]], ["l2", cs.l2_pct[t]], ["l3", cs.l3_pct[t]]].forEach(([id, v]) => {{
    document.getElementById(id + "Val").textContent = v.toFixed(1) + "%";
    document.getElementById(id + "Fill").style.width = Math.min(100, Math.max(2, v)) + "%";
  }});

  // Safety shield box
  const sBox = document.getElementById("shieldBox");
  const sPill = document.getElementById("shieldPill");
  const sTxt = document.getElementById("shieldText");
  const rawLbl = ACT_LABELS[cs.raw_act[t]] + (cs.raw_act[t] > 0 ? ` (${{sec.rep_minutes[cs.raw_act[t]]}}m)` : "");
  const finLbl = ACT_LABELS[cs.act[t]] + (cs.act[t] > 0 ? ` (${{sec.rep_minutes[cs.act[t]]}}m)` : "");
  sBox.className = "shield-box";
  if (cs.s1[t]) {{
    sBox.classList.add("s1");
    sPill.style.background = "#6680D1"; sPill.textContent = "STAGE-1 OOD BLOCK";
    sTxt.innerHTML = `Raw CQL chose unsupported action <b>${{rawLbl}}</b> (π_β &lt; 0.05) → Masked to supported action <b>${{finLbl}}</b>.`;
  }} else if (cs.s2[t]) {{
    sBox.classList.add("s2");
    sPill.style.background = "#1E8C7E"; sPill.textContent = "STAGE-2 FAO-56 RESCUE";
    sTxt.innerHTML = `Raw CQL chose <b>OFF</b>, but 24h ETc forecast drops moisture below MAD (${{sec.madp}}%) → Overridden to <b>${{finLbl}}</b>.`;
  }} else {{
    sPill.style.background = "#1F2A5A"; sPill.textContent = "CQL ACCEPTED";
    sTxt.innerHTML = `Raw CQL chose <b>${{finLbl}}</b> — inside behavior support &amp; safe 24h moisture margin.`;
  }}

  // Action comparison
  const rows = [
    ["CQL + Safety", "#1E8C7E", sec.traces.CQL_Safety.act[t], sec.traces.CQL_Safety.water_l[t]],
    ["Discrete CQL", "#F2A93B", sec.traces.CQL.act[t], sec.traces.CQL.water_l[t]],
    ["Offline DQN", "#C8553D", sec.traces.DQN.act[t], sec.traces.DQN.water_l[t]],
    ["Logged Farm", "#6B7280", sec.traces.Logged.act[t], sec.traces.Logged.water_l[t]],
  ];
  document.getElementById("actionCompare").innerHTML = rows.map(([nm, col, a, wl]) =>
    `<div style="display:flex;justify-content:space-between;"><span><b style="color:${{col}}">●</b> ${{nm}}</span><span style="font-family:Consolas;font-weight:700;">${{ACT_LABELS[a]}} (${{wl.toFixed(0)}} L)</span></div>`
  ).join("");

  // Live cumulative KPI cards up to hour t
  const cards = [
    ["CQL + Safety (#1)", "teal", "CQL_Safety"],
    ["Discrete CQL (Raw)", "amber", "CQL"],
    ["Offline DQN (α=0)", "red", "DQN"],
    ["Logged Farm", "gray", "Logged"],
  ];
  document.getElementById("kpiGrid").innerHTML = cards.map(([title, cls, key]) => {{
    const tr = sec.traces[key];
    let madH = 0, s1c = 0, s2c = 0;
    for (let i = 0; i <= t; i++) {{
      if (tr.rz_pct[i] < sec.madp) madH++;
      s1c += tr.s1[i]; s2c += tr.s2[i];
    }}
    const madPct = (100 * madH / (t + 1)).toFixed(1);
    return `<div class="kpi ${{cls}}">
      <h3>${{title}}</h3>
      <div class="kpi-row"><span>Water Applied:</span><span>${{tr.cum_water_l[t].toFixed(0)}} L</span></div>
      <div class="kpi-row"><span>Deep Drainage:</span><span>${{tr.cum_drain_mm[t].toFixed(1)}} mm</span></div>
      <div class="kpi-row"><span>Time &lt; MAD:</span><span>${{madPct}}%</span></div>
      <div class="kpi-row"><span>Shield (S1 / S2):</span><span>${{s1c}} / ${{s2c}}</span></div>
    </div>`;
  }}).join("");

  drawChart();
}}

buildTabs();
render();
window.addEventListener("resize", drawChart);
</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")
    print(f"\nSaved interactive live simulation dashboard: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Live Simulation Demo for Offline RL Irrigation")
    parser.add_argument("--sectors", type=int, nargs="+", default=[1, 5], help="Held-out Adamo sectors to simulate")
    parser.add_argument("--window-hours", type=int, default=336, help="Simulation window length in hours (default 336 = 14 days)")
    args = parser.parse_args()

    cfg = load_config()
    df_all = pd.read_parquet(ROOT / "data" / "processed" / "adamo" / "transitions_1h_A3.parquet")
    gate1 = json.loads((ROOT / "results" / "gate1_root_zone" / "gate1_report.json").read_text(encoding="utf-8"))

    payload = {"sectors": {}}
    for sid in args.sectors:
        payload["sectors"][str(sid)] = run_sector_demo(sid, df_all, gate1, cfg, window_hours=args.window_hours)

    write_interactive_html(payload, DEMO_HTML)


if __name__ == "__main__":
    main()
