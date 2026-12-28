# Bangkok PM2.5 Early Warning 🌫️

Will the air in Bangkok be unhealthy **tomorrow**?

This project predicts whether tomorrow's daily mean PM2.5 in Bangkok will exceed the
**Thai 24-hour standard of 37.5 µg/m³**. It uses today's air quality plus tomorrow's
weather forecast, and serves the prediction through a web API that pulls live data every time it is called.

Capstone 1 project for [ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp).

**🌐 Live dashboard:** https://bangkok-pm25-warning-eu.onrender.com ·
[tomorrow's forecast](https://bangkok-pm25-warning-eu.onrender.com/forecast) ·
[interactive docs](https://bangkok-pm25-warning-eu.onrender.com/docs) ·
[daily prediction log](forecast/history.csv)

[![Dashboard](images/dashboard.png)](https://bangkok-pm25-warning-eu.onrender.com)

![Bangkok daily PM2.5](images/pm25_timeseries.png)

## Problem

Every dry season, millions of people in Bangkok breathe air above the national PM2.5 standard.
Schools decide whether to keep children indoors, and people with asthma or heart disease
decide whether to go outside. They all need to know **a day ahead**, not when the air is already bad.

The simplest forecast is *"tomorrow will be like today"* (persistence). It is surprisingly good,
because PM2.5 changes slowly, but it misses the days when the air **turns** bad:
when the wind dies down, the pressure rises, or the rain stops.

**Goal:** build a model that beats persistence at warning about unhealthy days, and deploy it as an API.

- **Target:** `1` if tomorrow's daily mean PM2.5 > 37.5 µg/m³, else `0` (binary classification)
- **Metric:** ROC AUC for model selection; precision, recall and F1 at the chosen threshold
  (the classes are imbalanced, and accuracy would hide missed warnings)

## Data

| Source | Variables | Licence |
|---|---|---|
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (CAMS) | hourly PM2.5 | CC BY 4.0 |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) | temperature, humidity, precipitation, wind speed & direction, surface pressure | CC BY 4.0 |

- Location: central Bangkok (13.75 N, 100.50 E), 1 Jan 2023 – 27 Dec 2026, Asia/Bangkok time
- Hourly data is aggregated to **1,457 days**. Wind direction is converted into u/v components
  before averaging, because angles can't be averaged directly (359° and 1° are almost the same direction).
- The daily dataset is in [`data/bangkok_pm25_daily.csv`](data/bangkok_pm25_daily.csv).
  Re-create it with `python fetch_data.py`.

## EDA highlights

Notebook: [`notebooks/01_data_eda.ipynb`](notebooks/01_data_eda.ipynb)

![Share of unhealthy days by month](images/exceed_by_month.png)

- **Strong seasonality:** in January **57%** of days exceed the standard, in February 38% and in October 28%.
  In July–August it is **0%**, because the monsoon rain washes the air.
- **Persistence is strong:** today's PM2.5 and tomorrow's PM2.5 have a correlation of **0.79**.
- **Weather matters:** higher pressure (+0.40, stagnant air) goes with more dust.
  Humidity and rain go with less. Winds from the **north/east** (negative u, v) bring dust,
  while the south-west monsoon brings clean air.
- **Fewer bad days each year:** 26% of days exceed the standard in 2023–2024, 15% in 2025 and **7% in 2026**.
  The test year has only **26** positive days, so its scores carry more uncertainty.

## Modelling

Notebook: [`notebooks/02_training.ipynb`](notebooks/02_training.ipynb)

**Time-based split** (no shuffling, so the model never sees the future):

| Split | Period | Days | Unhealthy days |
|---|---|---|---|
| train | 2023–2024 | 725 | 26% |
| validation | 2025 | 365 | 15% |
| test | 2026 (used once) | 360 | 7% |

**Features (26):**
- today's PM2.5 (mean, max), lags, 3- and 7-day rolling means and day-to-day change
- today's weather, 3-day rain total and pressure change
- season encoded as sin/cos of the day of year
- **tomorrow's weather forecast** (`*_tmr`), which an operational system can get from a weather forecast API

**Experiments:** 3 model families × 2 feature sets, 64 configurations tuned on the 2025 validation year:
- Logistic Regression (`C`)
- Random Forest (`max_depth`, `min_samples_leaf`)
- XGBoost (`eta`, `max_depth`, `n_estimators`)

![Validation AUC](images/model_comparison.png)

**Findings:**
- With **today's data only**, ML barely beats persistence (best AUC 0.950 vs 0.944).
  Today's PM2.5 already says most of what can be known.
- **Adding tomorrow's weather forecast** gives the real gain: XGBoost reaches **AUC 0.965**.
- The decision threshold (**0.61**) is chosen on validation by maximising F1,
  instead of using the default 0.5.

**Final model:** XGBoost (`eta=0.03`, `max_depth=2`, `n_estimators=200`), retrained on 2023–2025.

**Test results, 2026** (26 unhealthy days out of 360):

| | AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Persistence ("same as today") | 0.923 | 0.52 | 0.54 | 0.53 |
| **XGBoost + weather forecast** | **0.954** | **0.72** | **0.69** | **0.71** |

The model caught **18 of 26** unhealthy days with **7 false alarms** in 334 clean days.
It warns about days that persistence can't see: on 24 Jan 2026, PM2.5 was 33 µg/m³ (below the standard),
the model gave a 66% chance of exceeding it, and the next day reached 42 µg/m³.

![ROC 2026](images/roc_2026.png) ![Feature importance](images/feature_importance.png)

## Project structure

```
├── data/bangkok_pm25_daily.csv   daily dataset (from fetch_data.py)
├── notebooks/
│   ├── 01_data_eda.ipynb         data collection + EDA
│   └── 02_training.ipynb         feature sets, model comparison, tuning, threshold
├── features.py                   shared: hourly -> daily, target, features
├── fetch_data.py                 download data from Open-Meteo
├── train.py                      train the final model -> models/
├── predict.py                    FastAPI service
├── static/index.html             web dashboard served at /
├── update_forecast.py            daily job: tomorrow's forecast -> forecast/
├── forecast/                     latest.json + history.csv (written by GitHub Actions)
├── .github/workflows/            daily-forecast.yml (06:00 Bangkok)
├── test_predict.py               example request
├── models/                       model.bin + model_meta.json
├── pyproject.toml, uv.lock       dependencies (uv)
└── Dockerfile
```

## How to run

### 1. Environment ([uv](https://docs.astral.sh/uv/))
```bash
pip install uv
uv sync            # creates .venv with the exact versions from uv.lock
```

### 2. (Optional) Re-download data and retrain
```bash
uv run python fetch_data.py --start 2023-01-01 --end 2026-12-27
uv run python train.py
```
`train.py` prints the validation AUC, chosen threshold and test metrics,
then saves `models/model.bin` and `models/model_meta.json`.

### 3. Run the API locally
```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
```
In another terminal:
```bash
uv run python test_predict.py          # POST /predict with a real day from 2026
curl http://localhost:9696/forecast    # live forecast for tomorrow
```

### 4. Docker
```bash
docker build -t pm25-warning .
docker run --rm -p 9696:9696 pm25-warning
```
Then use the same `test_predict.py` / `curl` commands as above.

### 5. Cloud deployment (Render)

The Docker image is deployed on [Render](https://render.com) (free web service, Frankfurt region),
built directly from this repository's `Dockerfile`. Every push to `main` redeploys it.

1. Render → **New → Web Service** → connect this GitHub repo
2. Runtime: **Docker**, Instance type: **Free**
3. Environment variable: `PORT=9696`
4. Deploy

**Live URL:** https://bangkok-pm25-warning-eu.onrender.com

```bash
curl https://bangkok-pm25-warning-eu.onrender.com/forecast
```

![Live forecast on Render](images/render_forecast.png)

> The free instance sleeps after 15 minutes without traffic, so the first request after that
> can take about 30–60 seconds.

### 6. Daily forecast job (GitHub Actions)

Open-Meteo's free API rate-limits (HTTP 429) the shared IP addresses of cloud hosts like Render.
So the forecast is also produced once a day by
[`.github/workflows/daily-forecast.yml`](.github/workflows/daily-forecast.yml),
at 06:00 Bangkok time. It runs `update_forecast.py` and commits:

- `forecast/latest.json`, the newest prediction
- `forecast/history.csv`, one row per day. This log will be compared with the PM2.5 that actually happened.

`/forecast` first tries live data. If Open-Meteo refuses, it serves this morning's snapshot
(`"source": "daily snapshot"`). Results are cached for one hour.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | web dashboard: tomorrow's warning, today's PM2.5 band, prediction log |
| GET | `/health` | status, threshold, number of features |
| GET | `/history` | daily prediction log as JSON |
| GET | `/forecast` | prediction for tomorrow: built from the last 9 days of PM2.5 and today's + tomorrow's weather forecast (Open-Meteo), live or from the daily snapshot |
| POST | `/predict` | predict from your own features: `{"features": {"pm25_mean": 33.0, ...}}` (all 26 columns from `models/model_meta.json`) |

Example response from `/forecast` (28 Dec 2026):
```json
{
  "date": "2026-12-28",
  "pm25_today": 21.9,
  "probability_exceed_tomorrow": 0.0471,
  "alert": false,
  "threshold": 0.61,
  "pm25_standard": 37.5,
  "generated_at": "2026-12-28T18:55+07:00",
  "source": "daily snapshot",
  "stale": false,
  "cached": false
}
```
Interactive docs: `http://localhost:9696/docs`

## Limitations

- **Modelled PM2.5:** CAMS is an atmospheric model at about 40 km resolution, not ground station measurements.
  Local hotspots are smoothed out. A next step is to validate against the Pollution Control Department's
  stations (Air4Thai) or OpenAQ.
- **Perfect-forecast assumption:** the `*_tmr` features use observed weather during training.
  Real forecasts have errors, so live performance will be somewhat lower than the test scores.
  Training on archived forecasts (Open-Meteo Historical Forecast API) would remove this gap.
- **Small positive class in 2026:** only 26 unhealthy days, so the test metrics have wide uncertainty.
- One location for the whole city.

## Acknowledgements

Weather and air-quality data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0),
based on Copernicus Atmosphere Monitoring Service (CAMS) and ERA5 (Copernicus Climate Change Service).
