"""Download hourly PM2.5 + weather for Bangkok and save the daily dataset.

Usage: python fetch_data.py --start 2023-01-01 --end 2026-12-27
"""
import argparse
import os

import pandas as pd
import requests

from features import LAT, LON, WEATHER_VARS, add_target, daily_from_hourly

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_hourly(url, variables, start, end):
    params = dict(latitude=LAT, longitude=LON, hourly=",".join(variables),
                  start_date=start, end_date=end, timezone="Asia/Bangkok")
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    return pd.DataFrame(r.json()["hourly"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-12-27")
    parser.add_argument("--out", default="data/bangkok_pm25_daily.csv")
    args = parser.parse_args()

    aq = fetch_hourly(AQ_URL, ["pm2_5"], args.start, args.end)
    wx = fetch_hourly(ARCHIVE_URL, WEATHER_VARS, args.start, args.end)
    daily = add_target(daily_from_hourly(aq.merge(wx, on="time")))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    daily.to_csv(args.out)
    print(f"saved {daily.shape} -> {args.out}")


if __name__ == "__main__":
    main()
