"""Train, compare and save the models.

    uv run python -m fraud_analyst.train --data data/full
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from fraud_analyst import evaluate as ev
from fraud_analyst.config import (
    ARTIFACTS,
    COSTS,
    DATA_DIR,
    FLAGGING_RULE,
    MODEL_VERSION,
    REVIEW_CAPACITY_PER_DAY,
    ROOT,
    SPLIT,
)
from fraud_analyst.data import enrich, load_ground_truth, load_tables
from fraud_analyst.features import CATEGORICAL, FEATURE_SETS, as_matrix, build_features
from fraud_analyst.model import FraudModel, Rule

LGB_PARAMS = {
    "objective": "binary", "metric": "average_precision", "learning_rate": 0.04,
    "num_leaves": 31, "min_child_samples": 80, "feature_fraction": 0.7, "bagging_fraction": 0.8,
    "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": 7, "deterministic": True,
    "force_row_wise": True,
}
XGB_PARAMS = {
    "objective": "binary:logistic", "eval_metric": "aucpr", "eta": 0.04, "max_depth": 6,
    "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.7, "lambda": 5.0, "seed": 7,
    "tree_method": "hist",
}


ROUNDS = {"lightgbm": 300, "xgboost": 350}


def split_masks(ts: pd.Series) -> tuple[dict, dict]:
    start, span = ts.min(), ts.max() - ts.min()
    at = {k: start + span * getattr(SPLIT, k) for k in ("warmup", "cv_start", "test_start")}
    masks = {
        "train": (ts >= at["warmup"]) & (ts < at["test_start"]),
        "test": ts >= at["test_start"],
    }
    return {k: v.to_numpy() for k, v in masks.items()}, at


def rolling_folds(ts: pd.Series, at: dict) -> list[tuple[pd.Timestamp, np.ndarray, np.ndarray]]:
    """(build date, training rows, scored rows) for each block. All end before the test period."""
    step = (at["test_start"] - at["cv_start"]) / SPLIT.folds
    folds = []
    for i in range(SPLIT.folds):
        start = at["cv_start"] + i * step
        end = at["test_start"] if i == SPLIT.folds - 1 else start + step
        folds.append((start, ((ts >= at["warmup"]) & (ts < start)).to_numpy(),
                      ((ts >= start) & (ts < end)).to_numpy()))
    return folds


def known_labels(tx: pd.DataFrame, reports: pd.DataFrame, cases: pd.DataFrame,
                 as_of: pd.Timestamp) -> np.ndarray:
    """1 if a fraud report had arrived by `as_of` and no investigation had cleared the payment.
    Later reports are unknown, so they count as 0."""
    reported = reports.loc[reports["reported_at"] < as_of, "transaction_id"]
    cleared = cases.loc[(cases["closed_at"] < as_of) & (cases["outcome"] == "CLEARED"),
                        "transaction_id"]
    ids = tx["transaction_id"]
    return (ids.isin(reported) & ~ids.isin(cleared)).to_numpy().astype(int)


def flagging_rules(y, amount, p, days) -> dict[str, Rule]:
    """Three ways to trade missed fraud against false alarms, set on validation data.

    savings:  lowest total cost on the validation data, whatever the workload.
    balanced: the likeliest payments, about as many a day as the team can review.
    precise:  best F1 against reported fraud. Unreported fraud counts as a false alarm there, which
              makes this cutoff strict.
    """
    saving = ev.expected_saving(p, amount, COSTS)
    likely = ev.best_f1_threshold(y, p)
    room = min(REVIEW_CAPACITY_PER_DAY * len(np.unique(days)), len(p))
    return {"savings": Rule(0.5, ev.best_threshold(y, amount, saving, COSTS)),
            "balanced": Rule(min(likely, float(np.sort(p)[-room])), np.inf),
            "precise": Rule(likely, np.inf)}


def fit_lightgbm(x, y):
    booster = lgb.train(LGB_PARAMS, lgb.Dataset(x, y), ROUNDS["lightgbm"])
    return booster, lambda rows: booster.predict(rows, raw_score=True)


def fit_xgboost(x, y):
    booster = xgb.train(XGB_PARAMS, xgb.DMatrix(x, y, enable_categorical=True), ROUNDS["xgboost"])
    return booster, lambda rows: booster.predict(
        xgb.DMatrix(rows, enable_categorical=True), output_margin=True)


def calibrate(margin, y) -> tuple[float, float]:
    fit = LogisticRegression(alpha=1e-6).fit(margin.reshape(-1, 1), y)
    return float(fit.coef_[0, 0]), float(fit.intercept_[0])


def run(data_dir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tables = load_tables(data_dir)
    started = time.perf_counter()
    features, state = build_features(tables)
    print(f"features: {len(features):,} rows in {time.perf_counter() - started:.0f}s", flush=True)

    tx = tables.transactions
    truth = tx[["transaction_id"]].merge(
        load_ground_truth(data_dir), on="transaction_id", how="left", validate="one_to_one")
    y_true = truth["is_fraud"].to_numpy().astype(int)
    masks, dates = split_masks(tx["timestamp"])
    # The model is built the moment the test period starts, so only reports in by then count.
    y = known_labels(tx, tables.fraud_reports, tables.cases, dates["test_start"])
    amount = tx["amount_inr"].to_numpy()
    days = tx["timestamp"].dt.floor("D").to_numpy()
    categories = {c: sorted(features.loc[masks["train"], c].dropna().unique()) for c in CATEGORICAL}

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("fraud-detection")
    specs = [
        ("LightGBM: transaction only", "basic", fit_lightgbm),
        ("LightGBM: + behaviour", "behavioural", fit_lightgbm),
        ("LightGBM: + behaviour + graph", "graph", fit_lightgbm),
        ("LightGBM: + behaviour + graph + context", "context", fit_lightgbm),
        ("XGBoost: + behaviour + graph + context", "context", fit_xgboost),
    ]
    train, test = masks["train"], masks["test"]
    folds = rolling_folds(tx["timestamp"], dates)
    # Reports for the last block are still arriving, so it does not set the calibration or cutoff.
    settled = np.logical_or.reduce([scored for _, _, scored in folds[:-1]])
    results, fitted = [], {}
    for name, feature_set, fit in specs:
        columns = FEATURE_SETS[feature_set]
        with mlflow.start_run(run_name=name):
            t0 = time.perf_counter()
            x = as_matrix(features, columns, categories)
            margin, fold_scores = np.full(len(x), np.nan), []
            for built, seen, scored in folds:
                known = known_labels(tx, tables.fraud_reports, tables.cases, built)
                margin[scored] = fit(x[seen], known[seen])[1](x[scored])
                fold_scores.append(ev.ranking(y[scored], margin[scored])["pr_auc"])
            booster, predict = fit(x[train], y[train])
            margin[test] = predict(x[test])
            seconds = time.perf_counter() - t0
            slope, intercept = calibrate(margin[settled], y[settled])
            p = 1 / (1 + np.exp(-(slope * margin + intercept)))
            saving = ev.expected_saving(p, amount, COSTS)
            rules = flagging_rules(y[settled], amount[settled], p[settled], days[settled])
            model = FraudModel(booster, columns, categories, (slope, intercept), rules,
                               FLAGGING_RULE, COSTS, MODEL_VERSION, {"name": name})
            truth_and_amount = (y_true[test], amount[test])
            result = {
                "name": name, "feature_set": feature_set, "n_features": len(columns),
                "train_seconds": seconds,
                "validation": {"pr_auc": float(np.mean(fold_scores)), "folds": fold_scores},
                "test": {
                    **ev.ranking(y_true[test], p[test]),
                    **ev.decision_quality(
                        *truth_and_amount, model.flag(p[test], amount[test]), COSTS),
                    "rules": {r: ev.decision_quality(
                        *truth_and_amount, model.flag(p[test], amount[test], r), COSTS)
                        for r in rules},
                    "capacity": ev.at_capacity(
                        *truth_and_amount, p[test], days[test], REVIEW_CAPACITY_PER_DAY),
                    "capacity_by_saving": ev.at_capacity(
                        *truth_and_amount, saving[test], days[test], REVIEW_CAPACITY_PER_DAY),
                },
                "pr_curve": ev.pr_curve(y_true[test], p[test]),
            }
            mlflow.log_params({"feature_set": feature_set, "n_features": len(columns),
                               "algorithm": name.split(":")[0]})
            mlflow.log_metrics({
                "val_pr_auc": result["validation"]["pr_auc"], "train_seconds": seconds,
                **{f"test_{k}": v for k, v in result["test"].items() if not isinstance(v, dict)}})
        results.append(result)
        fitted[name] = (model, p)
        print(f"{name}: val {result['validation']['pr_auc']:.3f}, "
              f"test {result['test']['pr_auc']:.3f} PR-AUC", flush=True)

    # Choose on validation only. XGBoost is a comparison, not a serving candidate.
    served = max((r for r in results if r["name"].startswith("LightGBM")),
                 key=lambda r: r["validation"]["pr_auc"])["name"]
    model, p = fitted[served]
    columns = model.columns
    flagged = model.flag(p, amount)

    def lift(new: int, old: int) -> dict:
        return ev.paired_bootstrap(y_true[test], fitted[specs[new][0]][1][test],
                                   fitted[specs[old][0]][1][test], days[test])

    by_type = (
        pd.DataFrame({"type": truth["fraud_type"][test], "hit": flagged[test],
                      "amount": amount[test]})
        .dropna(subset=["type"]).groupby("type")
        .agg(payments=("hit", "size"), recall=("hit", "mean"), value=("amount", "sum")))
    naive = known_labels(tx, tables.fraud_reports, tables.cases, pd.Timestamp.max)
    delay = (
        tables.fraud_reports.merge(tx[["transaction_id", "timestamp"]], on="transaction_id")
        .pipe(lambda d: (d["reported_at"] - d["timestamp"]).dt.total_seconds() / 86400))
    psi = {c: ev.psi(features.loc[masks["train"], c], features.loc[test, c]) for c in columns}
    metrics = {
        "model_version": MODEL_VERSION, "served_model": served,
        "flagging_rule": model.rule,
        "rules": {k: {"min_probability": r.min_probability,
                      "min_saving": None if np.isinf(r.min_saving) else r.min_saving}
                  for k, r in model.rules.items()},
        "data_source": data_dir.name,
        "synthetic_data": True,
        "split": {k: v.isoformat() for k, v in dates.items()},
        "rows": {k: int(v.sum()) for k, v in masks.items()},
        "test_fraud_rate": float(y_true[test].mean()),
        "costs": COSTS.__dict__,
        "models": results,
        "graph_lift": lift(2, 1),
        "context_lift": lift(3, 2),
        "recall_by_type": [{"type": k, **v} for k, v in by_type.to_dict("index").items()],
        "label_delay_days": {f"p{q}": float(np.percentile(delay, q)) for q in (10, 50, 90)},
        "train_reports_missing_at_build": int((naive - y)[masks["train"]].sum()),
        "drift": {
            "score_psi": ev.psi(pd.Series(p[settled]), pd.Series(p[test])),
            "features": sorted(({"feature": k, "psi": v} for k, v in psi.items()),
                               key=lambda d: -d["psi"]),
        },
    }

    served_rows = enrich(tables, tx[test].reset_index(drop=True))
    served_rows["fraud_probability"] = p[test]
    served_rows["flagged"] = flagged[test]
    served_rows["expected_saving"] = model.saving(p, amount)[test]
    served_rows.to_parquet(out / "scored.parquet")
    features[test].to_parquet(out / "features.parquet")
    features.loc[tables.cases["transaction_id"]].to_parquet(out / "case_features.parquet")
    joblib.dump(model, out / "model.joblib")
    joblib.dump(state, out / "state.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("graph", metrics["graph_lift"], "| context", metrics["context_lift"], "| served:", served, flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    run(args.data, args.out)
