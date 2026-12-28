"""Daily job (run by GitHub Actions): make tomorrow's forecast and save it in the repo.

- forecast/latest.json  : the newest prediction (read by the API as a fallback)
- forecast/history.csv  : one row per day, to compare predictions with what really happened

Usage: python update_forecast.py
"""
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from predict import fetch_recent_hourly, forecast_from_hourly

OUT_DIR = "forecast"


def main():
    now = datetime.now(ZoneInfo("Asia/Bangkok"))
    today = pd.Timestamp(now.date())
    result = forecast_from_hourly(fetch_recent_hourly(), today)
    result["generated_at"] = now.isoformat(timespec="minutes")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/latest.json", "w") as f_out:
        json.dump(result, f_out, indent=2)

    path = f"{OUT_DIR}/history.csv"
    row = pd.DataFrame([result])
    if os.path.exists(path):
        history = pd.read_csv(path)
        history = history[history["date"] != result["date"]]   # re-running a day replaces it
        row = pd.concat([history, row], ignore_index=True)
    row.to_csv(path, index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
