"""Shared data preparation used by fetch_data.py, train.py and predict.py."""
import numpy as np
import pandas as pd

LAT, LON = 13.75, 100.50              # Bangkok
PM25_STANDARD = 37.5                  # Thai 24-hour PM2.5 standard (µg/m³)
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                "wind_speed_10m", "wind_direction_10m", "surface_pressure"]
WEATHER = ["temp", "rh", "rain", "wind", "u", "v", "pressure"]


def daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly PM2.5 + weather (Open-Meteo columns) -> one row per day."""
    h = hourly.copy()
    h["time"] = pd.to_datetime(h["time"])
    rad = np.deg2rad(h["wind_direction_10m"])
    h["u"] = -h["wind_speed_10m"] * np.sin(rad)   # + = wind blowing toward the east
    h["v"] = -h["wind_speed_10m"] * np.cos(rad)   # + = wind blowing toward the north
    h["date"] = h["time"].dt.floor("D")
    daily = h.groupby("date").agg(
        pm25_mean=("pm2_5", "mean"),
        pm25_max=("pm2_5", "max"),
        temp=("temperature_2m", "mean"),
        rh=("relative_humidity_2m", "mean"),
        rain=("precipitation", "sum"),
        wind=("wind_speed_10m", "mean"),
        u=("u", "mean"),
        v=("v", "mean"),
        pressure=("surface_pressure", "mean"),
        n_hours=("pm2_5", "count"),
    )
    daily = daily[daily["n_hours"] >= 20].drop(columns="n_hours")
    return daily.asfreq("D")


def add_target(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["pm25_tomorrow"] = d["pm25_mean"].shift(-1)
    d["target"] = (d["pm25_tomorrow"] > PM25_STANDARD).astype("float")
    d.loc[d["pm25_tomorrow"].isnull(), "target"] = np.nan
    return d


def make_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Features for day t. Uses data up to day t, plus tomorrow's weather (forecast)."""
    d = daily
    f = pd.DataFrame(index=d.index)
    f["pm25_mean"] = d["pm25_mean"]
    f["pm25_max"] = d["pm25_max"]
    f["pm25_lag1"] = d["pm25_mean"].shift(1)
    f["pm25_lag2"] = d["pm25_mean"].shift(2)
    f["pm25_roll3"] = d["pm25_mean"].rolling(3).mean()
    f["pm25_roll7"] = d["pm25_mean"].rolling(7).mean()
    f["pm25_change"] = d["pm25_mean"] - d["pm25_mean"].shift(1)
    for col in WEATHER:
        f[col] = d[col]
    f["pressure_change"] = d["pressure"] - d["pressure"].shift(1)
    f["rain_3d"] = d["rain"].rolling(3).sum()
    doy = d.index.day_of_year
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    for col in WEATHER:
        f[col + "_tmr"] = d[col].shift(-1)
    f["pressure_change_tmr"] = f["pressure_tmr"] - f["pressure"]
    return f
