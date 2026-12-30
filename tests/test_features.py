import copy

import pandas as pd
import pytest

from fraud_analyst.data import enrich, load_tables
from fraud_analyst.evidence import FACTS
from fraud_analyst.features import FEATURE_SETS, build_features, to_records


def test_future_cannot_change_the_past(dataset):
    tables = load_tables(dataset)
    full, _ = build_features(tables)
    cut = tables.transactions["timestamp"].iloc[2000]
    past = copy.copy(tables)
    past.transactions = tables.transactions[tables.transactions["timestamp"] <= cut]
    reports = tables.fraud_reports
    past.fraud_reports = reports[reports["reported_at"] < cut]
    early, _ = build_features(past)
    pd.testing.assert_frame_equal(full.loc[early.index], early)


def test_fraud_counts_only_after_it_is_reported(dataset):
    tables = load_tables(dataset)
    features, _ = build_features(tables)
    tx = tables.transactions.set_index("transaction_id")
    reports = tables.fraud_reports.assign(
        device=lambda d: tx.loc[d["transaction_id"], "device_id"].to_numpy())
    shared = tx[tx["device_id"] == "DEV0085"]
    for tid, row in shared.iloc[::20].iterrows():
        known = reports[(reports["device"] == "DEV0085")
                        & (reports["reported_at"] < row["timestamp"])]
        assert features.loc[tid, "device_reports_known"] == len(known)
    first = shared.index[0]
    assert features.loc[first, "device_reports_known"] == 0


def test_simultaneous_payments_do_not_see_each_other(dataset):
    tables = load_tables(dataset)
    pair = tables.transactions.iloc[[100, 100]].copy()
    pair["transaction_id"] = ["A", "B"]
    tables.transactions = pair.reset_index(drop=True)
    features, _ = build_features(tables)
    assert features["cust_txn_count"].tolist() == [0, 0]


def test_peek_matches_replay_and_leaves_state_alone(dataset):
    tables = load_tables(dataset)
    full, _ = build_features(tables)
    last = tables.transactions.iloc[[-1]]
    earlier = copy.copy(tables)
    earlier.transactions = tables.transactions.iloc[:-1]
    _, state = build_features(earlier)
    record = next(iter(to_records(enrich(tables, last))))
    first, second = state.peek(record), state.peek(record)
    assert pd.DataFrame([first]).equals(pd.DataFrame([second]))
    expected = full.iloc[[-1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.DataFrame([first]), expected, check_dtype=False)


def test_out_of_order_payment_is_rejected(dataset):
    tables = load_tables(dataset)
    _, state = build_features(tables)
    with pytest.raises(ValueError):
        state.compute(next(iter(to_records(enrich(tables, tables.transactions.head(1))))))


def test_day_of_week(dataset):
    tables = load_tables(dataset)
    features, _ = build_features(tables)
    assert (features["day_of_week"].to_numpy()
            == tables.transactions["timestamp"].dt.day_of_week.to_numpy()).all()


def test_every_feature_has_a_plain_description(dataset):
    features, _ = build_features(load_tables(dataset))
    assert set(features.columns) == set(FEATURE_SETS["context"]) == set(FACTS)
