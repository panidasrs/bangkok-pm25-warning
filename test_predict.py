"""Send one real day from the dataset to the running service (POST /predict)."""
import pandas as pd
import requests

from features import make_features

daily = pd.read_csv("data/bangkok_pm25_daily.csv", parse_dates=["date"], index_col="date")
day = "2026-01-24"   # PM2.5 was below the standard today, but tomorrow exceeded it
features = make_features(daily).loc[day].to_dict()

r = requests.post("http://localhost:9696/predict", json={"features": features}, timeout=10)
print(day, "->", r.json())
print("actual PM2.5 the next day:", round(daily.loc[day, "pm25_tomorrow"], 1))
