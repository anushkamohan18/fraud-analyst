"""Show how much ignoring the reporting delay would flatter the model.

    uv run python -m fraud_analyst.leakage

Trains the same model twice. The honest run counts a fraud report only once it has arrived. The
leaky run pretends every report arrives one second after the payment, so its history features know
about fraud that nobody had discovered yet.
"""

import copy
import json

import pandas as pd

from fraud_analyst import evaluate as ev
from fraud_analyst.config import ARTIFACTS, DATA_DIR
from fraud_analyst.data import load_ground_truth, load_tables
from fraud_analyst.features import CATEGORICAL, FEATURE_SETS, as_matrix, build_features
from fraud_analyst.train import fit_lightgbm, known_labels, split_masks


def main() -> None:
    tables = load_tables(DATA_DIR)
    tx = tables.transactions
    truth = tx[["transaction_id"]].merge(load_ground_truth(DATA_DIR), on="transaction_id")
    y_true = truth["is_fraud"].to_numpy()
    masks, dates = split_masks(tx["timestamp"])
    y = known_labels(tx, tables.fraud_reports, tables.cases, dates["test_start"])  # same labels for both

    leaky = copy.copy(tables)
    times = tx.set_index("transaction_id")["timestamp"]
    leaky.fraud_reports = tables.fraud_reports.assign(
        reported_at=lambda r: times.loc[r["transaction_id"]].to_numpy() + pd.Timedelta(seconds=1))

    result = {}
    for name, source in {"honest": tables, "leaky": leaky}.items():
        features, _ = build_features(source)
        categories = {c: sorted(features.loc[masks["train"], c].dropna().unique())
                      for c in CATEGORICAL}
        _, predict = fit_lightgbm(as_matrix(features, FEATURE_SETS["context"], categories)[masks["train"]],
                                 y[masks["train"]])
        result[name] = ev.ranking(
            y_true[masks["test"]],
            predict(as_matrix(features, FEATURE_SETS["context"], categories)[masks["test"]]))
    print(json.dumps(result, indent=2))
    (ARTIFACTS / "leakage.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
