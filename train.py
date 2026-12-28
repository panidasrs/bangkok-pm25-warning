"""Train the final model (best configuration from notebooks/02_training.ipynb).

1. fit on 2023-2024, pick the probability threshold that maximises F1 on 2025
2. refit on 2023-2025 and report metrics on 2026 (test, used once)
3. save models/model.bin (DictVectorizer + XGBoost pipeline) and models/model_meta.json

Usage: python train.py
"""
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from features import PM25_STANDARD, make_features

DATA = "data/bangkok_pm25_daily.csv"
PARAMS = dict(n_estimators=200, learning_rate=0.03, max_depth=2,
              subsample=0.8, colsample_bytree=0.8, random_state=1, n_jobs=-1)


def build():
    return make_pipeline(DictVectorizer(sparse=False), XGBClassifier(**PARAMS))


def to_dicts(X):
    return X.to_dict(orient="records")


def main():
    daily = pd.read_csv(DATA, parse_dates=["date"], index_col="date")
    X = make_features(daily)
    y = daily["target"]
    ok = X.notnull().all(axis=1) & y.notnull()
    X, y = X[ok], y[ok].astype(int)

    X_tr, y_tr = X.loc["2023":"2024"], y.loc["2023":"2024"]
    X_va, y_va = X.loc["2025"], y.loc["2025"]
    X_te, y_te = X.loc["2026"], y.loc["2026"]

    # 1. threshold on validation
    model = build().fit(to_dicts(X_tr), y_tr)
    p_val = model.predict_proba(to_dicts(X_va))[:, 1]
    ths = np.round(np.arange(0.05, 0.95, 0.01), 2)
    threshold = float(ths[np.argmax([f1_score(y_va, p_val >= t) for t in ths])])
    print(f"validation AUC {roc_auc_score(y_va, p_val):.3f} | threshold {threshold}")

    # 2. final model on train + validation, evaluate on test
    final = build().fit(to_dicts(pd.concat([X_tr, X_va])), pd.concat([y_tr, y_va]))
    p_te = final.predict_proba(to_dicts(X_te))[:, 1]
    pred = (p_te >= threshold).astype(int)
    metrics = dict(auc=roc_auc_score(y_te, p_te), precision=precision_score(y_te, pred),
                   recall=recall_score(y_te, pred), f1=f1_score(y_te, pred))
    print("test 2026:", {k: round(v, 3) for k, v in metrics.items()})

    # 3. save
    os.makedirs("models", exist_ok=True)
    with open("models/model.bin", "wb") as f_out:
        pickle.dump(final, f_out)
    meta = dict(feature_columns=list(X.columns), prob_threshold=threshold,
                pm25_standard=PM25_STANDARD, params=PARAMS,
                trained_on="2023-01-01..2025-12-31",
                test_2026={k: round(v, 4) for k, v in metrics.items()})
    with open("models/model_meta.json", "w") as f_out:
        json.dump(meta, f_out, indent=2)
    print("saved models/model.bin and models/model_meta.json")


if __name__ == "__main__":
    main()
