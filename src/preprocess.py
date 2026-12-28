"""Stage 1: Data preprocessing, sensor cleaning, hourly alignment, and FAO-56 ET0/ETc.

Processes:
1. Primary dataset: Adamo et al. (2026) — 5 sectors, Arnesano (Apulia, Italy), 2025.
   Uses `02_processed_data/merged/dataset_zone_{1..5}.csv` for sensor & actuator signals
   combined with clean hourly ERA5 reanalysis from Open-Meteo.
2. Secondary dataset: Manzano et al. (2023) — strawberry farm, Itaguá (Paraguay), 2022.
   Uses `D_moisture.txt`, `D_flowmeter.txt`, `D_valve.txt` + hourly ERA5 reanalysis.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import load_config
from src.fao56 import fetch_era5_hourly, compute_hourly_et0_fao56, compute_kc_series


def despike_series(s: pd.Series, window: int = 9, threshold: float = 15.0) -> pd.Series:
    """Remove isolated single-point spikes relative to rolling median of valid points."""
    out = s.copy()
    valid = out.dropna()
    if len(valid) < window:
        return out
    med = valid.rolling(window=window, center=True, min_periods=3).median()
    spikes = (valid - med).abs() > threshold
    out.loc[spikes[spikes].index] = np.nan
    return out


def assign_segment_ids(valid_mask: np.ndarray) -> np.ndarray:
    """Assign integer segment IDs (>=0) to contiguous True runs; -1 where False."""
    seg = np.full(len(valid_mask), -1, dtype=int)
    cur_id = -1
    in_seg = False
    for i, ok in enumerate(valid_mask):
        if ok:
            if not in_seg:
                cur_id += 1
                in_seg = True
            seg[i] = cur_id
        else:
            in_seg = False
    return seg


def preprocess_adamo(cfg: dict) -> dict:
    adamo_dir = Path(cfg["paths"]["adamo_dir"])
    weather_dir = Path(cfg["paths"]["weather_dir"])
    out_dir = Path(cfg["paths"]["processed_dir"]) / "adamo"
    out_dir.mkdir(parents=True, exist_ok=True)

    site = cfg["sites"]["adamo"]
    pp = cfg["preprocessing"]

    # 1. Fetch clean hourly ERA5 weather & compute FAO-56 ET0
    era5_path = weather_dir / "era5_arnesano_2025.csv"
    weather = fetch_era5_hourly(
        latitude=site["latitude"],
        longitude=site["longitude"],
        start_date=site["start_date"],
        end_date=site["end_date"],
        timezone=site["timezone"],
        cache_path=era5_path,
    )
    weather["et0_mm_h"] = compute_hourly_et0_fao56(
        weather, latitude_deg=site["latitude"], elevation_m=site["elevation_m"]
    )
    # Cross-check against Open-Meteo's FAO ET0
    valid_et = weather[["et0_mm_h", "et0_fao_evapotranspiration"]].dropna()
    et_corr = float(valid_et["et0_mm_h"].corr(valid_et["et0_fao_evapotranspiration"]))
    et_mae = float((valid_et["et0_mm_h"] - valid_et["et0_fao_evapotranspiration"]).abs().mean())
    print(f"[Adamo ERA5] {len(weather)} hourly rows | ET0 vs Open-Meteo: r={et_corr:.4f}, MAE={et_mae:.4f} mm/h")

    weather = weather.set_index("ts").sort_index()
    summary = {"et0_corr_openmeteo": et_corr, "et0_mae_openmeteo": et_mae, "sectors": {}}

    for z_int, scfg in site["sectors"].items():
        z = int(z_int)
        raw_path = adamo_dir / "02_processed_data" / "merged" / f"dataset_zone_{z}.csv"
        df = pd.read_csv(raw_path, parse_dates=["ts"]).sort_values("ts")

        # Clean 10-min soil moisture: physical range (0, 115] -> clip 100 (exact 0 is stalled probe fault)
        sm = df["soil_moisture"].where((df["soil_moisture"] > 0.0) & (df["soil_moisture"] <= 115.0)).clip(upper=100.0)
        sm = despike_series(sm, window=pp["spike_window"], threshold=pp["spike_threshold_pct"])
        df["sm_clean"] = sm

        # Clean EC (0..5000 uS/cm) and pH (3..9)
        df["ec_clean"] = df["ec"].where(df["ec"].between(0.0, 5000.0))
        df["ph_clean"] = df["ph"].where(df["ph"].between(3.0, 9.0))

        # Resample to 1-hour regular grid
        df_h = df.set_index("ts").resample("1h").agg(
            sm_raw_obs=("sm_clean", "mean"),
            ec=("ec_clean", "mean"),
            ph=("ph_clean", "mean"),
            irr_min=("irrigation_duration_minutes", "sum"),
            liters=("liters_total", "sum"),
        )
        # Ensure exact flow rate consistency (sector 5 = 0.4 L/min, sectors 1-4 = 1.1 L/min)
        df_h["irr_min"] = df_h["irr_min"].fillna(0.0).clip(0.0, 60.0)
        df_h["liters"] = df_h["irr_min"] * float(scfg["flow_rate_lpm"])

        # Join clean hourly ERA5 weather
        df_h = df_h.join(
            weather[
                [
                    "temperature_2m",
                    "relative_humidity_2m",
                    "dew_point_2m",
                    "precipitation",
                    "shortwave_radiation",
                    "wind_speed_10m",
                    "surface_pressure",
                    "et0_mm_h",
                    "et0_fao_evapotranspiration",
                ]
            ],
            how="left",
        )
        df_h["rain_mm_h"] = df_h["precipitation"].fillna(0.0).clip(lower=0.0)

        # Determine active growing/irrigation window:
        # from first valid moisture reading to min(last valid moisture, last irrigation + active_tail_days)
        first_sm = df_h["sm_raw_obs"].first_valid_index()
        last_sm = df_h["sm_raw_obs"].last_valid_index()
        irr_idx = df_h.index[df_h["irr_min"] > 0]
        last_irr = irr_idx.max() if len(irr_idx) > 0 else last_sm
        active_end = min(last_sm, last_irr + pd.Timedelta(days=int(pp["active_tail_days"])))
        df_h = df_h.loc[first_sm:active_end].copy()

        # Trim trailing flatline in soil moisture if any (constant for >= 24h)
        valid_sm = df_h["sm_raw_obs"].dropna()
        if len(valid_sm) > 24:
            rev_std = valid_sm.iloc[::-1].rolling(24).std()
            varying = rev_std[rev_std > 0.01]
            if not varying.empty:
                df_h = df_h.loc[: varying.index[0]].copy()

        # Flag real vs short-gap interpolated moisture
        df_h["sm_is_observed"] = df_h["sm_raw_obs"].notna().astype(int)
        df_h["sm_obs_interp"] = df_h["sm_raw_obs"].interpolate(
            method="time", limit=int(pp["max_gap_interp_hours"])
        )
        # Forward/backward fill EC only moderately (limit 12h), else sector median (for state feature stability)
        ec_med = float(df_h["ec"].median()) if df_h["ec"].notna().any() else 0.0
        df_h["ec_filled"] = df_h["ec"].interpolate(method="time", limit=12).fillna(ec_med)

        # Days since start & FAO-56 Kc / ETc
        days_since = (df_h.index - df_h.index[0]).total_seconds() / 86400.0
        df_h["days_since_start"] = days_since
        df_h["kc"] = compute_kc_series(days_since, scfg["kc"], scfg["stages_days"])
        df_h["etc_mm_h"] = df_h["et0_mm_h"] * df_h["kc"]

        # Convert probe 0-100% to approximate VWC (m3/m3) using vwc_scale
        scale = float(scfg["vwc_scale"])
        df_h["theta_obs_vwc"] = df_h["sm_raw_obs"] * (scale / 100.0)
        df_h["theta_interp_vwc"] = df_h["sm_obs_interp"] * (scale / 100.0)

        # Contiguous segment IDs where interpolated moisture is valid
        df_h["segment_id"] = assign_segment_ids(df_h["sm_obs_interp"].notna().to_numpy())
        df_h["sector"] = z

        # Strictly causal rolling weather summaries (t-24 .. t-1, excluding current hour t)
        df_h["et0_past_24h"] = df_h["et0_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
        df_h["etc_past_24h"] = df_h["etc_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
        df_h["rain_past_24h"] = df_h["rain_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
        # Future 24h rain (sum of t+1 .. t+24)
        df_h["rain_next_24h"] = (
            df_h["rain_mm_h"].iloc[::-1].rolling(24, min_periods=1).sum().iloc[::-1].shift(-1).fillna(0.0)
        )
        # Strictly causal past-24h irrigation history (t-24 .. t-1, NEVER including current action a_t!)
        df_h["water_past_24h_L"] = df_h["liters"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
        df_h["irr_min_past_24h"] = df_h["irr_min"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)

        # Strictly causal hours since last irrigation BEFORE hour t (>= 1 if irrigated at t-1)
        hrs_since = []
        last_i = None
        for idx_i, val in enumerate(df_h["irr_min"].to_numpy()):
            hrs_since.append(float(idx_i - last_i) if last_i is not None else 168.0)
            if val > 0:
                last_i = idx_i
        df_h["hours_since_irr"] = np.minimum(hrs_since, 336.0)

        # 6-hour moisture delta
        df_h["sm_delta_6h"] = (df_h["sm_obs_interp"] - df_h["sm_obs_interp"].shift(6)).fillna(0.0)

        out_path = out_dir / f"sector_{z}_hourly.parquet"
        df_h.reset_index().to_parquet(out_path, index=False)

        ok = df_h["sm_obs_interp"].notna().to_numpy()
        n_trans = int(np.sum(ok[:-1] & ok[1:]))
        n_irr_valid = int(((df_h["irr_min"] > 0) & df_h["sm_obs_interp"].notna()).sum())
        info = {
            "sector": z,
            "crop": scfg["crop"],
            "start": str(df_h.index[0]),
            "end": str(df_h.index[-1]),
            "total_hours": int(len(df_h)),
            "observed_hours": int(df_h["sm_is_observed"].sum()),
            "valid_hours_after_interp": int(df_h["sm_obs_interp"].notna().sum()),
            "transitions": n_trans,
            "irr_hours_total": int((df_h["irr_min"] > 0).sum()),
            "irr_hours_valid": n_irr_valid,
            "total_liters": float(df_h["liters"].sum()),
            "total_rain_mm": float(df_h["rain_mm_h"].sum()),
            "total_et0_mm": float(df_h["et0_mm_h"].sum()),
            "sm_mean_pct": float(df_h["sm_raw_obs"].mean()),
            "sm_std_pct": float(df_h["sm_raw_obs"].std()),
            "pct_below_mad_obs": float((df_h["sm_raw_obs"].dropna() < scfg["madp"]).mean() * 100.0),
            "pct_above_fc_obs": float((df_h["sm_raw_obs"].dropna() > scfg["fc"]).mean() * 100.0),
        }
        summary["sectors"][str(z)] = info
        print(
            f"  Sector {z} ({scfg['label']}): {info['total_hours']}h total, "
            f"{info['observed_hours']}h obs, {info['valid_hours_after_interp']}h valid ({n_trans} trans), "
            f"{n_irr_valid} irr_h, {info['total_liters']:.0f}L, "
            f"<MAD={info['pct_below_mad_obs']:.1f}%, >FC={info['pct_above_fc_obs']:.1f}%"
        )

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def preprocess_manzano(cfg: dict) -> dict:
    manz_dir = Path(cfg["paths"]["manzano_dir"])
    weather_dir = Path(cfg["paths"]["weather_dir"])
    out_dir = Path(cfg["paths"]["processed_dir"]) / "manzano"
    out_dir.mkdir(parents=True, exist_ok=True)

    site = cfg["sites"]["manzano"]
    pp = cfg["preprocessing"]

    # Fetch ERA5 weather for Itagua, Paraguay
    era5_path = weather_dir / "era5_itagua_2022.csv"
    weather = fetch_era5_hourly(
        latitude=site["latitude"],
        longitude=site["longitude"],
        start_date=site["start_date"],
        end_date=site["end_date"],
        timezone=site["timezone"],
        cache_path=era5_path,
    )
    weather["et0_mm_h"] = compute_hourly_et0_fao56(
        weather, latitude_deg=site["latitude"], elevation_m=site["elevation_m"]
    )
    valid_et = weather[["et0_mm_h", "et0_fao_evapotranspiration"]].dropna()
    et_corr = float(valid_et["et0_mm_h"].corr(valid_et["et0_fao_evapotranspiration"]))
    print(f"[Manzano ERA5] {len(weather)} hourly rows | ET0 vs Open-Meteo: r={et_corr:.4f}")
    weather = weather.set_index("ts").sort_index()

    dm = pd.read_csv(manz_dir / "D_moisture.txt")
    dflow = pd.read_csv(manz_dir / "D_flowmeter.txt")
    dv = pd.read_csv(manz_dir / "D_valve.txt")

    dm["ts"] = pd.to_datetime(dm["time_stamp"])
    dflow["ts"] = pd.to_datetime(dflow["time_stamp"])
    dv["ts"] = pd.to_datetime(dv["time_stamp"])

    # Clean moisture
    sm_s = dm.set_index("ts")["moisture"].sort_index()
    sm_s = sm_s.where(sm_s.between(0.0, 100.0))
    sm_s = despike_series(sm_s, window=pp["spike_window"], threshold=pp["spike_threshold_pct"])
    sm_h = sm_s.resample("1h").mean()

    # Flowmeter is cumulative liters; compute hourly positive increment
    fl_s = dflow.set_index("ts")["litres"].sort_index()
    fl_h_max = fl_s.resample("1h").max().ffill()
    liters_h = fl_h_max.diff().fillna(0.0).clip(lower=0.0)

    # Valve relay (sampled every ~5 min): fraction open * 60 min
    vl_s = dv.set_index("ts")["relay"].sort_index()
    irr_min_h = (vl_s.resample("1h").mean().fillna(0.0) * 60.0).clip(0.0, 60.0)

    idx = pd.date_range(sm_h.index.min(), sm_h.index.max(), freq="1h")
    df_h = pd.DataFrame(index=idx)
    df_h.index.name = "ts"
    df_h["sm_raw_obs"] = sm_h.reindex(idx)
    df_h["valve_relay_min"] = irr_min_h.reindex(idx).fillna(0.0)
    df_h["liters"] = liters_h.reindex(idx).fillna(0.0)
    # D_valve.txt relay was open with 0 flow in many hours (dSM=+0.04%),
    # whereas D_flowmeter.txt (liters > 0) reflects true water delivery (dSM=+1.24%/h).
    # Define effective irrigation duration from verified positive flowmeter delivery.
    med_flow_lph = float(df_h.loc[df_h["liters"] > 0, "liters"].median())
    df_h["irr_min"] = np.where(df_h["liters"] > 0.0, np.clip(df_h["liters"] / max(med_flow_lph, 1.0) * 60.0, 5.0, 60.0), 0.0)
    df_h["ec"] = 0.0
    df_h["ec_filled"] = 0.0
    df_h["ph"] = 6.5

    # Join ERA5
    df_h = df_h.join(
        weather[
            [
                "temperature_2m",
                "relative_humidity_2m",
                "dew_point_2m",
                "precipitation",
                "shortwave_radiation",
                "wind_speed_10m",
                "surface_pressure",
                "et0_mm_h",
                "et0_fao_evapotranspiration",
            ]
        ],
        how="left",
    )
    df_h["rain_mm_h"] = df_h["precipitation"].fillna(0.0).clip(lower=0.0)
    df_h["sm_is_observed"] = df_h["sm_raw_obs"].notna().astype(int)
    df_h["sm_obs_interp"] = df_h["sm_raw_obs"].interpolate(
        method="time", limit=int(pp["max_gap_interp_hours"])
    )

    days_since = (df_h.index - df_h.index[0]).total_seconds() / 86400.0
    df_h["days_since_start"] = days_since
    df_h["kc"] = compute_kc_series(days_since, site["kc"], site["stages_days"])
    df_h["etc_mm_h"] = df_h["et0_mm_h"] * df_h["kc"]

    scale = float(site["vwc_scale"])
    df_h["theta_obs_vwc"] = df_h["sm_raw_obs"] * (scale / 100.0)
    df_h["theta_interp_vwc"] = df_h["sm_obs_interp"] * (scale / 100.0)
    df_h["segment_id"] = assign_segment_ids(df_h["sm_obs_interp"].notna().to_numpy())
    df_h["sector"] = 0

    df_h["et0_past_24h"] = df_h["et0_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
    df_h["etc_past_24h"] = df_h["etc_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
    df_h["rain_past_24h"] = df_h["rain_mm_h"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
    df_h["rain_next_24h"] = (
        df_h["rain_mm_h"].iloc[::-1].rolling(24, min_periods=1).sum().iloc[::-1].shift(-1).fillna(0.0)
    )
    # Strictly causal past-24h irrigation history (t-24 .. t-1, NEVER including current action a_t!)
    df_h["water_past_24h_L"] = df_h["liters"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)
    df_h["irr_min_past_24h"] = df_h["irr_min"].shift(1).rolling(24, min_periods=1).sum().fillna(0.0)

    hrs_since = []
    last_i = None
    for idx_i, val in enumerate(df_h["irr_min"].to_numpy()):
        hrs_since.append(float(idx_i - last_i) if last_i is not None else 168.0)
        if val > 0:
            last_i = idx_i
    df_h["hours_since_irr"] = np.minimum(hrs_since, 336.0)
    df_h["sm_delta_6h"] = (df_h["sm_obs_interp"] - df_h["sm_obs_interp"].shift(6)).fillna(0.0)

    out_path = out_dir / "manzano_hourly.parquet"
    df_h.reset_index().to_parquet(out_path, index=False)

    ok = df_h["sm_obs_interp"].notna().to_numpy()
    n_trans = int(np.sum(ok[:-1] & ok[1:]))
    info = {
        "start": str(df_h.index[0]),
        "end": str(df_h.index[-1]),
        "total_hours": int(len(df_h)),
        "observed_hours": int(df_h["sm_is_observed"].sum()),
        "valid_hours_after_interp": int(df_h["sm_obs_interp"].notna().sum()),
        "transitions": n_trans,
        "irr_hours_valve_relay": int((df_h["valve_relay_min"] > 0).sum()),
        "irr_hours_flow": int((df_h["liters"] > 0).sum()),
        "relay_no_flow_hours": int(((df_h["valve_relay_min"] > 0) & (df_h["liters"] == 0)).sum()),
        "flow_no_relay_hours": int(((df_h["valve_relay_min"] == 0) & (df_h["liters"] > 0)).sum()),
        "total_liters": float(df_h["liters"].sum()),
        "total_rain_mm": float(df_h["rain_mm_h"].sum()),
        "total_et0_mm": float(df_h["et0_mm_h"].sum()),
        "sm_mean_pct": float(df_h["sm_raw_obs"].mean()),
        "sm_std_pct": float(df_h["sm_raw_obs"].std()),
        "pct_below_mad_obs": float((df_h["sm_raw_obs"].dropna() < site["madp"]).mean() * 100.0),
        "pct_above_fc_obs": float((df_h["sm_raw_obs"].dropna() > site["fc"]).mean() * 100.0),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(
        f"  Manzano (Strawberry): {info['total_hours']}h total, "
        f"{info['observed_hours']}h obs, {info['valid_hours_after_interp']}h valid ({n_trans} trans), "
        f"{info['irr_hours_flow']} flow_h (relay_h={info['irr_hours_valve_relay']}, relay_no_flow={info['relay_no_flow_hours']}), {info['total_liters']:.0f}L, "
        f"<MAD={info['pct_below_mad_obs']:.1f}%, >FC={info['pct_above_fc_obs']:.1f}%"
    )
    return info


if __name__ == "__main__":
    cfg = load_config()
    preprocess_adamo(cfg)
    preprocess_manzano(cfg)
