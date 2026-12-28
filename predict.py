"""PM2.5 early-warning web service.

GET  /health    -> service status
GET  /forecast  -> live: pulls the last week of PM2.5 + today's and tomorrow's weather
                   forecast from Open-Meteo and predicts whether tomorrow exceeds 37.5 µg/m³
POST /predict   -> predict from a feature dict you send (works offline)

Run: uvicorn predict:app --host 0.0.0.0 --port 9696
"""
import json
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from features import LAT, LON, WEATHER_VARS, daily_from_hourly, make_features

with open("models/model.bin", "rb") as f_in:
    model = pickle.load(f_in)
with open("models/model_meta.json") as f_in:
    META = json.load(f_in)
COLUMNS = META["feature_columns"]
THRESHOLD = META["prob_threshold"]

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


def fetch_recent_hourly() -> pd.DataFrame:
    common = dict(latitude=LAT, longitude=LON, past_days=9, forecast_days=2,
                  timezone="Asia/Bangkok")
    aq = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality",
                      params={**common, "hourly": "pm2_5"}, timeout=30)
    wx = requests.get("https://api.open-meteo.com/v1/forecast",
                      params={**common, "hourly": ",".join(WEATHER_VARS)}, timeout=30)
    aq.raise_for_status(); wx.raise_for_status()
    return pd.DataFrame(aq.json()["hourly"]).merge(pd.DataFrame(wx.json()["hourly"]), on="time")


def forecast_from_hourly(hourly: pd.DataFrame, today: pd.Timestamp) -> dict:
    daily = daily_from_hourly(hourly)
    feats = make_features(daily)
    if today not in feats.index or feats.loc[today].isnull().any():
        raise HTTPException(status_code=503, detail="not enough recent data to build features")
    result = score(feats.loc[today].to_dict())
    return {"date": str(today.date()),
            "pm25_today": round(float(daily.loc[today, "pm25_mean"]), 1),
            **result}


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD, "n_features": len(COLUMNS)}


@app.post("/predict")
def predict(body: Features):
    return score(body.features)


@app.get("/forecast")
def forecast():
    today = pd.Timestamp(datetime.now(ZoneInfo("Asia/Bangkok")).date())
    try:
        hourly = fetch_recent_hourly()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Open-Meteo request failed: {e}")
    return forecast_from_hourly(hourly, today)


@app.get("/", include_in_schema=False)
def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/docs")