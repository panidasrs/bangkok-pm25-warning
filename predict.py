"""PM2.5 early-warning web service.

GET  /health    -> service status
GET  /forecast  -> live: pulls the last week of PM2.5 + today's and tomorrow's weather
                   forecast from Open-Meteo and predicts whether tomorrow exceeds 37.5 µg/m³
GET  /history   -> daily prediction log (forecast/history.csv)
POST /predict   -> predict from a feature dict you send (works offline)
GET  /          -> web dashboard (static/index.html)

Run: uvicorn predict:app --host 0.0.0.0 --port 9696
"""
import json
import pickle
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from features import LAT, LON, WEATHER_VARS, daily_from_hourly, make_features

with open("models/model.bin", "rb") as f_in:
    model = pickle.load(f_in)
with open("models/model_meta.json") as f_in:
    META = json.load(f_in)
COLUMNS = META["feature_columns"]
THRESHOLD = META["prob_threshold"]

CACHE_SECONDS = 3600          # forecasts change slowly: call Open-Meteo at most once an hour
_cache = {"time": 0.0, "result": None}

# Saved every morning by GitHub Actions (update_forecast.py). Used when Open-Meteo
# rate-limits the server's IP address.
REPO_RAW = "https://raw.githubusercontent.com/panidasrs/bangkok-pm25-warning/main"
SNAPSHOT_URL = f"{REPO_RAW}/forecast/latest.json"
HISTORY_URL = f"{REPO_RAW}/forecast/history.csv"
_history_cache = {"time": 0.0, "rows": None}

app = FastAPI(title="Bangkok PM2.5 early warning")


class Features(BaseModel):
    features: dict[str, float]


def score(features: dict) -> dict:
    missing = [c for c in COLUMNS if c not in features]
    if missing:
        raise HTTPException(status_code=422, detail=f"missing features: {missing}")
    row = {c: float(features[c]) for c in COLUMNS}
    prob = float(model.predict_proba([row])[0, 1])
    return {"probability_exceed_tomorrow": round(prob, 4),
            "alert": prob >= THRESHOLD,
            "threshold": THRESHOLD,
            "pm25_standard": META["pm25_standard"]}


def get_json(url: str, params: dict, retries: int = 1) -> dict:
    """GET with a short back-off when Open-Meteo answers 429 (rate limit)."""
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        if attempt < retries - 1:
          time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def fetch_recent_hourly() -> pd.DataFrame:
    common = dict(latitude=LAT, longitude=LON, past_days=9, forecast_days=2,
                  timezone="Asia/Bangkok")
    aq = get_json("https://air-quality-api.open-meteo.com/v1/air-quality",
                  {**common, "hourly": "pm2_5"})
    wx = get_json("https://api.open-meteo.com/v1/forecast",
                  {**common, "hourly": ",".join(WEATHER_VARS)})
    return pd.DataFrame(aq["hourly"]).merge(pd.DataFrame(wx["hourly"]), on="time")


def forecast_from_hourly(hourly: pd.DataFrame, today: pd.Timestamp) -> dict:
    daily = daily_from_hourly(hourly)
    feats = make_features(daily)
    if today not in feats.index or feats.loc[today].isnull().any():
        raise HTTPException(status_code=503, detail="not enough recent data to build features")
    result = score(feats.loc[today].to_dict())
    return {"date": str(today.date()),
            "pm25_today": round(float(daily.loc[today, "pm25_mean"]), 1),
            **result}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD, "n_features": len(COLUMNS)}


@app.get("/history")
def history():
    """Daily prediction log written by GitHub Actions (forecast/history.csv)."""
    if _history_cache["rows"] is not None and time.time() - _history_cache["time"] < CACHE_SECONDS:
        return _history_cache["rows"]
    try:
        rows = pd.read_csv(HISTORY_URL).to_dict(orient="records")
    except Exception as e:
        if _history_cache["rows"] is not None:
            return _history_cache["rows"]
        raise HTTPException(status_code=503, detail=f"prediction log unavailable ({e})")
    _history_cache.update(time=time.time(), rows=rows)
    return rows


@app.post("/predict")
def predict(body: Features):
    return score(body.features)


@app.get("/forecast")
def forecast():
    today = pd.Timestamp(datetime.now(ZoneInfo("Asia/Bangkok")).date())
    cached = _cache["result"]
    if cached and cached["date"] == str(today.date()) and time.time() - _cache["time"] < CACHE_SECONDS:
        return {**cached, "cached": True}
    try:
        result = {**forecast_from_hourly(fetch_recent_hourly(), today), "source": "live"}
    except requests.RequestException as e:
        try:   # Open-Meteo unavailable from this server: use this morning's saved forecast
            snapshot = requests.get(SNAPSHOT_URL, timeout=15)
            snapshot.raise_for_status()
            result = {**snapshot.json(), "source": "daily snapshot"}
        except requests.RequestException:
            if cached:
                return {**cached, "cached": True, "stale": True}
            raise HTTPException(status_code=503,
                                detail=f"Weather data provider unavailable, try again later ({e})")
    result["stale"] = result["date"] != str(today.date())
    _cache.update(time=time.time(), result=result)
    return {**result, "cached": False}
