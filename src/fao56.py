"""ERA5 weather fetcher (Open-Meteo archive) and hourly FAO-56 Penman-Monteith ET0 / ETc.

Implements Allen et al. (1998) FAO Irrigation and Drainage Paper No. 56, Equation 53
for hourly reference evapotranspiration (ET0, mm/h) and logarithmic 10m->2m wind conversion.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
import requests


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "shortwave_radiation",
    "wind_speed_10m",
    "surface_pressure",
    "et0_fao_evapotranspiration",
]


def fetch_era5_hourly(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    timezone: str,
    cache_path: Path,
) -> pd.DataFrame:
    """Fetch or load cached hourly ERA5 reanalysis via Open-Meteo Historical Weather API."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return pd.read_csv(cache_path, parse_dates=["ts"])

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "wind_speed_unit": "ms",  # m/s directly
        "timezone": timezone,
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    hourly = data["hourly"]
    df = pd.DataFrame({"ts": pd.to_datetime(hourly["time"])})
    for col in HOURLY_VARS:
        df[col] = pd.to_numeric(hourly[col], errors="coerce")
    df.to_csv(cache_path, index=False)
    return df


def wind_10m_to_2m(u10_ms: np.ndarray | pd.Series) -> np.ndarray:
    """FAO-56 Eq. 47: Convert wind speed at 10 m height to 2 m height (m/s)."""
    factor = 4.87 / math.log(67.8 * 10.0 - 5.42)
    return np.asarray(u10_ms, dtype=float) * factor


def compute_hourly_et0_fao56(
    df: pd.DataFrame,
    latitude_deg: float,
    elevation_m: float,
) -> np.ndarray:
    """Compute hourly FAO-56 Penman-Monteith reference ET0 (mm/h), Allen et al. (1998) Eq. 53.

    Required columns in df:
        ts (datetime), temperature_2m (°C), relative_humidity_2m (%),
        dew_point_2m (°C), shortwave_radiation (W/m²), wind_speed_10m (m/s),
        surface_pressure (hPa)
    """
    t_c = df["temperature_2m"].to_numpy(dtype=float)
    rh = np.clip(df["relative_humidity_2m"].to_numpy(dtype=float), 1.0, 100.0)
    rs_wm2 = np.clip(df["shortwave_radiation"].to_numpy(dtype=float), 0.0, None)
    u2 = np.clip(wind_10m_to_2m(df["wind_speed_10m"].to_numpy(dtype=float)), 0.0, None)

    # Atmospheric pressure in kPa (fallback to FAO-56 Eq. 7 if missing)
    if "surface_pressure" in df.columns and df["surface_pressure"].notna().all():
        p_kpa = df["surface_pressure"].to_numpy(dtype=float) * 0.1
    else:
        p_kpa = np.full_like(t_c, 101.3 * ((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)

    # Psychrometric constant gamma (kPa/°C), FAO-56 Eq. 8
    gamma = 0.000665 * p_kpa

    # Saturation vapor pressure e0(T) (kPa), Eq. 11
    e_sat = 0.6108 * np.exp((17.27 * t_c) / (t_c + 237.3))

    # Actual vapor pressure ea (kPa) from dew point if available, else RH
    if "dew_point_2m" in df.columns and df["dew_point_2m"].notna().all():
        td = df["dew_point_2m"].to_numpy(dtype=float)
        e_act = 0.6108 * np.exp((17.27 * td) / (td + 237.3))
        e_act = np.minimum(e_act, e_sat)
    else:
        e_act = e_sat * (rh / 100.0)

    # Slope of saturation vapor pressure curve Delta (kPa/°C), Eq. 13
    delta = (4098.0 * e_sat) / ((t_c + 237.3) ** 2)

    # Convert W/m² to MJ/(m²·h): 1 W/m² = 0.0036 MJ/(m²·h)
    rs_mj = rs_wm2 * 0.0036

    # Net shortwave radiation Rns (albedo = 0.23), Eq. 38
    rns = (1.0 - 0.23) * rs_mj

    # Extraterrestrial radiation Ra for hourly period (MJ/(m²·h)), Eq. 28
    doy = df["ts"].dt.dayofyear.to_numpy(dtype=float)
    hour = df["ts"].dt.hour.to_numpy(dtype=float)
    phi = math.radians(latitude_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * math.pi * doy / 365.0)
    decl = 0.409 * np.sin(2.0 * math.pi * doy / 365.0 - 1.39)
    # Approximate solar hour angle using local clock hour (mid-hour)
    omega = (math.pi / 12.0) * ((hour + 0.5) - 12.0)
    omega1 = omega - math.pi / 24.0
    omega2 = omega + math.pi / 24.0
    g_sc = 0.0820  # MJ m^-2 min^-1
    ra = (
        (12.0 * 60.0 / math.pi)
        * g_sc
        * dr
        * ((omega2 - omega1) * math.sin(phi) * np.sin(decl)
           + math.cos(phi) * np.cos(decl) * (np.sin(omega2) - np.sin(omega1)))
    )
    ra = np.clip(ra, 0.0, None)

    # Clear-sky radiation Rso (Eq. 37)
    rso = (0.75 + 2.0e-5 * elevation_m) * ra

    # Relative shortwave radiation Rs/Rso (bounded in [0.3, 1.0]; use 0.7 at night)
    rs_rso = np.where(rso > 0.05, np.clip(rs_mj / np.maximum(rso, 1e-6), 0.3, 1.0), 0.7)

    # Net outgoing longwave radiation Rnl (MJ/(m²·h)), Eq. 39 (hourly Stefan-Boltzmann)
    sigma_hr = 4.903e-9 / 24.0
    t_k4 = (t_c + 273.16) ** 4
    rnl = sigma_hr * t_k4 * (0.34 - 0.14 * np.sqrt(np.maximum(e_act, 0.0))) * (1.35 * rs_rso - 0.35)

    # Net radiation Rn (MJ/(m²·h))
    rn = rns - rnl

    # Soil heat flux G (MJ/(m²·h)), FAO-56 Eq. 45-46: 0.1*Rn daytime, 0.5*Rn nighttime
    g_flux = np.where(rs_mj > 0.01, 0.1 * rn, 0.5 * rn)

    # Hourly FAO-56 Penman-Monteith Eq. 53
    num = 0.408 * delta * (rn - g_flux) + gamma * (37.0 / (t_c + 273.0)) * u2 * np.maximum(e_sat - e_act, 0.0)
    den = delta + gamma * (1.0 + 0.34 * u2)
    et0 = np.clip(num / np.maximum(den, 1e-6), 0.0, None)
    return et0


def compute_kc_series(days_since_start: np.ndarray, kc_vals: list[float], stages_days: list[int]) -> np.ndarray:
    """Piecewise-linear FAO-56 single crop coefficient Kc(t) across 4 growth stages."""
    kc_ini, kc_mid, kc_end = kc_vals
    l_ini, l_dev, l_mid, l_late = stages_days
    d = np.asarray(days_since_start, dtype=float)
    kc = np.empty_like(d, dtype=float)

    t1 = l_ini
    t2 = t1 + l_dev
    t3 = t2 + l_mid
    t4 = t3 + l_late

    for i, day in enumerate(d):
        if day <= t1:
            kc[i] = kc_ini
        elif day <= t2:
            kc[i] = kc_ini + (kc_mid - kc_ini) * (day - t1) / max(l_dev, 1)
        elif day <= t3:
            kc[i] = kc_mid
        elif day <= t4:
            kc[i] = kc_mid + (kc_end - kc_mid) * (day - t3) / max(l_late, 1)
        else:
            kc[i] = kc_end
    return kc
