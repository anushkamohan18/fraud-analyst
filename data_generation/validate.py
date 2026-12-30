"""Quality checks: uv run --no-sync python -m data_generation.validate --size sample|full"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

SCHEMA = {
    "customers": ["customer_id", "created_at", "home_city", "home_state", "segment"],
    "accounts": ["account_id", "customer_id", "issuer_bank", "opened_at", "account_type"],
    "devices": ["device_id", "device_type", "os", "first_seen_at"],
    "merchants": ["merchant_id", "category", "city", "onboarded_at"],
    "transactions": [
        "transaction_id", "timestamp", "customer_id", "account_id", "device_id", "merchant_id",
        "ip_id", "email_id", "card_id", "amount_inr", "payment_method", "city", "status",
        "failure_reason",
    ],
    "fraud_reports": ["transaction_id", "reported_at", "source"],
    "cases": ["case_id", "transaction_id", "opened_at", "closed_at", "outcome", "typology",
              "summary", "is_synthetic"],
    "ground_truth": ["transaction_id", "is_fraud", "fraud_type", "ring_id"],
}  # fmt: skip
NULLABLE = {("transactions", "card_id"), ("transactions", "failure_reason"),
            ("ground_truth", "fraud_type"), ("ground_truth", "ring_id")}  # fmt: skip


def load(path: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(path / f"{name}.parquet") for name in SCHEMA}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(f"dataset check failed: {message}")


def check_integrity(t: dict[str, pd.DataFrame]) -> None:
    """Schema, keys and time ordering. Raises ValueError on the first problem."""
    for name, columns in SCHEMA.items():
        require(list(t[name].columns) == columns, f"{name} columns")
        for c in columns:
            if (name, c) not in NULLABLE:
                require(t[name][c].notna().all(), f"{name}.{c} has nulls")
        for c in t[name].select_dtypes("datetime").columns:
            require(t[name][c].dt.tz is None, f"{name}.{c} timezone")
        require(t[name].iloc[:, 0].is_unique, f"{name} primary key")
    tx, reports, cases, truth = t["transactions"], t["fraud_reports"], t["cases"], t["ground_truth"]
    require(tx["timestamp"].between("2025-07-01", "2026-07-01", inclusive="left").all(), "period")
    require(
        tx[["timestamp", "transaction_id"]].apply(tuple, axis=1).is_monotonic_increasing, "order"
    )
    for key, table, start in (
        ("customer_id", "customers", "created_at"), ("account_id", "accounts", "opened_at"),
        ("device_id", "devices", "first_seen_at"), ("merchant_id", "merchants", "onboarded_at"),
    ):  # fmt: skip
        begun = tx[key].map(t[table].set_index(key)[start])
        require(begun.notna().all(), f"transactions.{key} foreign key")
        require((begun < tx["timestamp"]).all(), f"{table} used before {start}")
    accounts = t["accounts"].merge(t["customers"], on="customer_id", how="left")
    require(accounts["created_at"].notna().all(), "accounts.customer_id foreign key")
    require((accounts["opened_at"] >= accounts["created_at"]).all(), "account before customer")
    owner = tx["account_id"].map(t["accounts"].set_index("account_id")["customer_id"])
    require((owner == tx["customer_id"]).all(), "account belongs to another customer")
    require((tx["card_id"].notna() == (tx["payment_method"] == "CARD")).all(), "card_id nulls")
    require(
        (tx["failure_reason"].isna() == (tx["status"] == "SUCCESS")).all(), "failure_reason nulls"
    )
    require((tx["amount_inr"] > 0).all(), "amount")
    when = tx.set_index("transaction_id")["timestamp"]
    r_time, c_time = reports["transaction_id"].map(when), cases["transaction_id"].map(when)
    require(r_time.notna().all() and c_time.notna().all(), "report or case foreign key")
    require((reports["reported_at"] > r_time).all(), "reported_at after transaction")
    require((cases["opened_at"] > c_time).all(), "opened_at after transaction")
    require((cases["closed_at"] > cases["opened_at"]).all(), "closed_at after opened_at")
    require(cases["transaction_id"].is_unique, "one case per transaction")
    reported = cases["transaction_id"].map(reports.set_index("transaction_id")["reported_at"])
    confirmed = cases["outcome"] == "CONFIRMED_FRAUD"
    require((reported <= cases["closed_at"])[confirmed].all(), "confirmed case without a report")
    require(set(truth["transaction_id"]) == set(tx["transaction_id"]), "ground_truth coverage")
    require((truth["fraud_type"].notna() == (truth["is_fraud"] == 1)).all(), "fraud_type nulls")
    require((truth["is_fraud"] == 1)[truth["ring_id"].notna()].all(), "ring_id on legitimate")


def labelled(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return t["transactions"].merge(t["ground_truth"], on="transaction_id").merge(
        t["fraud_reports"], on="transaction_id", how="left"
    ).sort_values(["timestamp", "transaction_id"], ignore_index=True)  # fmt: skip


def auc(y, x) -> float:
    a = roc_auc_score(y, x)
    return round(float(max(a, 1 - a)), 4)


def single_column_auc(t: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Best use of each column alone. Categories and IDs are scored by the fraud rate of the same
    value in the first 9 months and evaluated on the last 3, using true labels (an upper bound)."""
    df = labelled(t)
    y = df["is_fraud"].to_numpy()
    train = (df["timestamp"] < "2026-04-01").to_numpy()
    out = {"amount_inr": auc(y, df["amount_inr"]), "row_position": auc(y, np.arange(len(df)))}
    out["card_id is null"] = auc(y, df["card_id"].isna())
    out["failure_reason is null"] = auc(y, df["failure_reason"].isna())
    out["transaction_id (sorted)"] = auc(y, df["transaction_id"].rank())
    extra = df[["timestamp"]].copy()
    extra["hour"] = df["timestamp"].dt.hour
    joins = [("customers", "customer_id", ["home_city", "segment"], "created_at"),
             ("accounts", "account_id", ["issuer_bank", "account_type"], "opened_at"),
             ("devices", "device_id", ["device_type", "os"], "first_seen_at"),
             ("merchants", "merchant_id", ["category", "city"], "onboarded_at")]  # fmt: skip
    for table, key, columns, start in joins:
        ref = t[table].set_index(key)
        for c in columns:
            extra[f"{table}.{c}"] = df[key].map(ref[c]).to_numpy()
        age = (df["timestamp"] - df[key].map(ref[start])).dt.total_seconds()
        out[f"age since {table}.{start}"] = auc(y, age)
    for c in ("customer_id", "account_id", "device_id", "merchant_id", "ip_id", "email_id",
              "card_id", "payment_method", "city", "status", "failure_reason"):  # fmt: skip
        extra[c] = df[c].fillna("none")
    prior = y[train].mean()
    for c in extra.columns.drop("timestamp"):
        g = pd.DataFrame({"k": extra.loc[train, c], "y": y[train]}).groupby("k")["y"]
        rate = (g.sum() + 20 * prior) / (g.count() + 20)
        out[c] = auc(y[~train], extra.loc[~train, c].map(rate).fillna(prior))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def past_only_features(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Simple customer-habit features. No graph features and no report history."""
    df = labelled(t)
    g = df.groupby("customer_id")
    logamt = np.log1p(df["amount_inr"])
    x = pd.DataFrame({"log_amount": logamt, "hour": df["timestamp"].dt.hour})
    x["n_prior"] = g.cumcount()
    mean = (logamt.groupby(df["customer_id"]).cumsum() - logamt) / x["n_prior"].where(
        x["n_prior"] > 0
    )
    x["amount_vs_mean"] = logamt - mean
    x["gap_seconds"] = g["timestamp"].diff().dt.total_seconds()
    x["gap_5"] = (df["timestamp"] - g["timestamp"].shift(5)).dt.total_seconds()
    for c in ("device_id", "merchant_id", "ip_id", "city", "email_id"):
        x[f"prior_uses_{c}"] = df.groupby(["customer_id", c]).cumcount()
    customers = t["customers"].set_index("customer_id")
    x["away"] = df["city"] != df["customer_id"].map(customers["home_city"])
    x["tenure"] = (df["timestamp"] - df["customer_id"].map(customers["created_at"])).dt.days
    x["device_age"] = (
        df["timestamp"] - df["device_id"].map(t["devices"].set_index("device_id")["first_seen_at"])
    ).dt.days
    category = df["merchant_id"].map(t["merchants"].set_index("merchant_id")["category"])
    x["category"] = pd.Categorical(category).codes
    x["method"] = pd.Categorical(df["payment_method"]).codes
    return x.astype(float)


def difficulty(t: dict[str, pd.DataFrame], cutoff: str = "2026-04-01") -> dict:
    """Train before the cut-off, test after it, scored against the hidden truth."""
    df, x = labelled(t), past_only_features(t)
    train = (df["timestamp"] < cutoff).to_numpy()
    y = df["is_fraud"].to_numpy()
    known = (df["reported_at"] < cutoff).to_numpy().astype(int)
    result: dict = {"test_fraud_rate": round(float(y[~train].mean()), 4)}
    for name, target in (("reported_labels", known), ("true_labels", y)):
        model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=5, early_stopping=False, random_state=0,
        ).fit(x[train], target[train])  # fmt: skip
        score = model.predict_proba(x[~train])[:, 1]
        top = np.argsort(-score, kind="stable")[: int(0.01 * len(score))]
        kinds = df.loc[~train, "fraud_type"].to_numpy()
        flagged = np.isin(np.arange(len(score)), top)
        result[name] = {
            "roc_auc": round(float(roc_auc_score(y[~train], score)), 3),
            "pr_auc": round(float(average_precision_score(y[~train], score)), 3),
            "precision_at_1pct": round(float(y[~train][top].mean()), 3),
            "recall_at_1pct": round(float(y[~train][top].sum() / y[~train].sum()), 3),
            "recall_at_1pct_by_type": {
                k: round(float(flagged[kinds == k].mean()), 2)
                for k in sorted(set(df["fraud_type"].dropna())) if (kinds == k).any()
            },
        }  # fmt: skip
    return result


def summary(t: dict[str, pd.DataFrame]) -> dict:
    df = labelled(t)
    fraud = df[df["is_fraud"] == 1]
    month = df["timestamp"].dt.strftime("%Y-%m")
    delay = (df["reported_at"] - df["timestamp"]).dt.total_seconds() / 86400
    q = delay.groupby(df["source"]).quantile([0.1, 0.5, 0.9, 0.99]).unstack().round(1)
    q.loc["ALL"] = delay.quantile([0.1, 0.5, 0.9, 0.99]).round(1)
    cases = t["cases"].merge(t["ground_truth"], on="transaction_id")
    by_type = pd.crosstab(fraud["timestamp"].dt.strftime("%Y-%m"), fraud["fraud_type"])
    return {
        "rows": {k: len(v) for k, v in t.items()},
        "fraud_rate": round(float(df["is_fraud"].mean()), 4),
        "fraud_rate_by_month": df["is_fraud"].groupby(month).mean().round(4).to_dict(),
        "transactions_by_month": month.value_counts().sort_index().to_dict(),
        "fraud_by_month_and_type": by_type.to_dict("index"),
        "fraud_by_type": fraud["fraud_type"].value_counts().to_dict(),
        "fraud_never_reported": round(float(fraud["reported_at"].isna().mean()), 3),
        "fraud_never_reported_by_type": fraud["reported_at"].isna().groupby(fraud["fraud_type"]).mean().round(3).to_dict(),
        "reports_on_legitimate": round(float((df.loc[df["source"].notna(), "is_fraud"] == 0).mean()), 3),
        "reported_after_period": round(float((df["reported_at"].dropna() >= "2026-07-01").mean()), 3),
        "report_delay_days": q.to_dict("index"),
        "payment_methods": df["payment_method"].value_counts(normalize=True).round(3).to_dict(),
        "failed_share": round(float((df["status"] == "FAILED").mean()), 3),
        "failed_share_fraud": round(float((fraud["status"] == "FAILED").mean()), 3),
        "amount_quantiles_legitimate": df.loc[df["is_fraud"] == 0, "amount_inr"].quantile([0.05, 0.5, 0.95, 0.99]).to_dict(),
        "amount_quantiles_fraud": fraud["amount_inr"].quantile([0.05, 0.5, 0.95, 0.99]).to_dict(),
        "case_outcomes": cases["outcome"].value_counts().to_dict(),
        "case_typologies": cases["typology"].value_counts().to_dict(),
        "truly_fraud_share_by_outcome": cases.groupby("outcome")["is_fraud"].mean().round(3).to_dict(),
        "distinct_summaries": int(cases["summary"].nunique()),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["sample", "full"], default="sample")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    t = load(args.data / args.size)
    check_integrity(t)
    print(json.dumps(
        {"integrity": "ok", **summary(t), "single_column_auc": single_column_auc(t), "difficulty": difficulty(t)},
        indent=1, default=str, ensure_ascii=False))  # fmt: skip


if __name__ == "__main__":
    main()
