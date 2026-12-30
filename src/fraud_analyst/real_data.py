"""Run the modelling approach on real card payments.

    uv run python -m fraud_analyst.real_data      # downloads 150 MB the first time

Uses the public ULB dataset: 284,807 payments by European cardholders over two days in September
2013, 492 of them fraud. The bank replaced most columns with 28 anonymous components and removed
every customer, device and merchant ID. So this tests the model, the chronological validation and
the choice of cutoff on real fraud. It cannot test the behaviour, graph or context features.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_analyst import evaluate as ev
from fraud_analyst.config import ARTIFACTS, ROOT
from fraud_analyst.train import LGB_PARAMS

URL = "https://zenodo.org/records/7395559/files/creditcard.csv?download=1"
MD5 = "e90efcb83d69faf99fcab8b0255024de"
HOUR = 3600
FOLDS = [(12, 18), (18, 24), (24, 30), (30, 36)]  # hours scored; training uses everything before
TEST_FROM = 36  # the last 12 of 48 hours


def fetch(path: Path = ROOT / "data" / "real" / "creditcard.csv") -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"{path} does not match the published checksum")
    return pd.read_csv(path)


def fit_logistic(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
    return lambda rows: model.predict_proba(rows)[:, 1]


# Settings are compared on the folds, never on the test hours. Fraud is ten times rarer here than
# in the synthetic data, so smaller, more regularised trees are among the options.
CANDIDATES = {
    "main project settings": {},
    "small trees": {"num_leaves": 7, "min_child_samples": 200, "lambda_l2": 20.0},
    "small trees, slower": {"num_leaves": 7, "min_child_samples": 200, "lambda_l2": 20.0,
                            "learning_rate": 0.02, "feature_fraction": 0.4},
}


def fit_lightgbm(**params):
    def fit(x, y):
        booster = lgb.train({**LGB_PARAMS, **params}, lgb.Dataset(x, y), 300)
        return booster.predict
    return fit


def run() -> dict:
    data = fetch()
    hour = (data["Time"] / HOUR).to_numpy()
    # Exact repeats, so a payment cannot sit in both training and test. The first copy stays.
    keep = ~data.duplicated().to_numpy()
    data, hour = data[keep], hour[keep]
    x = data.drop(columns=["Time", "Class"]).assign(hour=hour % 24)
    y = data["Class"].to_numpy()
    test = hour >= TEST_FROM

    result = {"payments": len(data), "fraud": int(y.sum()), "test_payments": int(test.sum()),
              "test_fraud": int(y[test].sum()), "models": {}}
    models = {"logistic regression": fit_logistic,
              **{f"LightGBM, {k}": fit_lightgbm(**v) for k, v in CANDIDATES.items()}}
    scores = {}
    for name, fit in models.items():
        p, folds = np.full(len(y), np.nan), []
        for start, end in FOLDS:
            block = (hour >= start) & (hour < end)
            p[block] = fit(x[hour < start], y[hour < start])(x[block])
            folds.append(ev.ranking(y[block], p[block])["pr_auc"])
        p[test] = fit(x[~test], y[~test])(x[test])
        chosen = (hour >= FOLDS[0][0]) & ~test
        cutoff = ev.best_f1_threshold(y[chosen], p[chosen])
        flagged = p[test] >= cutoff
        c = ev.confusion(y[test], flagged)
        scores[name] = p[test]
        result["models"][name] = {
            "validation_pr_auc": float(np.mean(folds)), **ev.ranking(y[test], p[test]), **c,
            "precision": c["true_positives"] / max(int(flagged.sum()), 1),
            "recall": c["true_positives"] / int(y[test].sum())}
    result["chosen"] = max((m for m in models if m.startswith("LightGBM")),
                           key=lambda m: result["models"][m]["validation_pr_auc"])
    minutes = (hour[test] * 12).astype(int)  # resample five-minute blocks
    result["gain_over_logistic"] = ev.paired_bootstrap(
        y[test], scores[result["chosen"]], scores["logistic regression"], minutes)
    return result


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
    (ARTIFACTS / "real_data.json").write_text(json.dumps(out, indent=2))
