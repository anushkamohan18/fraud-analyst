"""Tests for the synthetic data. They build the sample in memory, then check files if present."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_generation import validate
from data_generation.cases import SOURCE_TEXT, clock, day, inr
from data_generation.config import DAY, PERIOD_START
from data_generation.generate import build, write

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def built():
    return build("sample")


@pytest.fixture(scope="module")
def tables(built):
    return built[0]


@pytest.fixture(scope="module")
def facts(built):
    return {f["transaction_id"]: f for f in built[1]}


def digest(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_integrity(tables):
    validate.check_integrity(tables)


def test_same_seed_gives_identical_files(tables, tmp_path):
    again, _ = build("sample")
    other, _ = build("sample", seed=7)
    write(tables, tmp_path / "a", {})
    write(again, tmp_path / "b", {})
    assert digest(tmp_path / "a") == digest(tmp_path / "b")
    assert not other["transactions"].equals(tables["transactions"])


def test_write_replaces_existing_dataset_and_leaves_nothing_behind(tables, tmp_path):
    write(tables, tmp_path / "sample", {"n": 1})
    write(tables, tmp_path / "sample", {"n": 2})
    assert [p.name for p in tmp_path.iterdir()] == ["sample"]
    assert '"n": 2' in (tmp_path / "sample" / "manifest.json").read_text()


@pytest.mark.parametrize(
    "table,column,value",
    [
        ("fraud_reports", "reported_at", pd.Timestamp("2025-01-01")),
        ("devices", "first_seen_at", pd.Timestamp("2027-01-01")),
        ("accounts", "customer_id", "CUS_missing"),
        ("transactions", "amount_inr", 0.0),
    ],
)
def test_integrity_check_catches_damage(tables, table, column, value):
    broken = dict(tables)
    broken[table] = tables[table].copy()
    broken[table][column] = value
    with pytest.raises(ValueError):
        validate.check_integrity(broken)


def test_fraud_profile(tables):
    s = validate.summary(tables)
    assert 0.01 <= s["fraud_rate"] <= 0.02
    assert len(s["fraud_by_type"]) == 5
    assert 0.2 <= s["fraud_never_reported"] <= 0.6
    assert 0 < s["reports_on_legitimate"] < 0.1
    fraud = validate.labelled(tables).query("is_fraud == 1")
    collusion = fraud.loc[fraud["fraud_type"] == "MERCHANT_COLLUSION", "timestamp"]
    assert collusion.min() >= pd.Timestamp("2026-01-01")  # appears late


def test_no_single_column_gives_fraud_away(tables):
    assert max(validate.single_column_auc(tables).values()) < 0.85


def test_no_formatting_artefacts(tables):
    """Seconds, paise and roundness must not reveal the label."""
    df = validate.labelled(tables)
    y, amount = df["is_fraud"], df["amount_inr"]
    for x in (df["timestamp"].dt.second, amount % 1 > 0, amount % 10 == 0, amount % 100 == 0):
        assert validate.auc(y, x) < 0.6


def test_difficulty_is_believable(tables):
    for result in (v for v in validate.difficulty(tables).values() if isinstance(v, dict)):
        assert 0.7 < result["roc_auc"] < 0.97
        assert result["pr_auc"] < 0.8


# ---- case notes -----------------------------------------------------------------------------


def test_case_facts_match_an_independent_recount(tables, facts):
    """Recompute the evidence with plain pandas filters, using only rows known at the time."""
    tx = tables["transactions"].merge(tables["fraud_reports"], on="transaction_id", how="left")
    tx = tx.merge(tables["customers"][["customer_id", "home_city"]], on="customer_id")
    for case in tables["cases"].itertuples():
        f = facts[case.transaction_id]
        row = tx[tx["transaction_id"] == case.transaction_id].iloc[0]
        t = row["timestamp"]
        past = tx[tx["timestamp"] < t]
        mine = past[past["customer_id"] == row["customer_id"]]
        last_day = mine[mine["timestamp"] >= t - pd.Timedelta(days=1)]
        on_card = last_day[(last_day["card_id"] == row["card_id"]) & last_day["card_id"].notna()]
        month = past[
            (past["device_id"] == row["device_id"])
            & (past["timestamp"] >= t - pd.Timedelta(days=30))
        ]
        reported = tx[
            (tx["reported_at"] <= case.closed_at) & (tx["transaction_id"] != case.transaction_id)
        ]
        at_merchant = reported[reported["merchant_id"] == row["merchant_id"]]
        assert f["amount"] == row["amount_inr"]
        assert (f["city"], f["home"]) == (row["city"], row["home_city"])
        assert f["n_prior"] == len(mine)
        if len(mine):
            assert f["median"] == pytest.approx(mine["amount_inr"].median())
            assert f["max"] == mine["amount_inr"].max()
        assert f["n_device"] == (mine["device_id"] == row["device_id"]).sum()
        assert f["n_city"] == (mine["city"] == row["city"]).sum()
        assert f["n_merchant"] == (mine["merchant_id"] == row["merchant_id"]).sum()
        assert f["n_night"] == (mine["timestamp"].dt.hour < 5).sum()
        assert f["n_day"] == len(last_day)
        assert f["n_day_small"] == (last_day["amount_inr"] < 500).sum()
        assert f["n_day_failed"] == (last_day["status"] == "FAILED").sum()
        assert f["n_card_small"] == (on_card["amount_inr"] < 500).sum()
        assert f["device_customers_30d"] == len({*month["customer_id"], row["customer_id"]})
        assert f["device_reports"] == (reported["device_id"] == row["device_id"]).sum()
        assert f["customer_reports"] == (reported["customer_id"] == row["customer_id"]).sum()
        assert f["merchant_reports"] == len(at_merchant)
        assert f["merchant_reported_customers"] == at_merchant["customer_id"].nunique()
        assert (
            f["merchant_payments"]
            == (
                (tx["merchant_id"] == row["merchant_id"]) & (tx["timestamp"] < case.closed_at)
            ).sum()
        )
        created = tables["customers"].set_index("customer_id")["created_at"][row["customer_id"]]
        seen = tables["devices"].set_index("device_id")["first_seen_at"][row["device_id"]]
        assert f["tenure_days"] == (t - created).days
        assert f["device_age_days"] == (t - seen).days
        assert day(f["device_first_seen"]) == seen.strftime("%d %b %Y")
        on_device = mine[mine["device_id"] == row["device_id"]]
        if len(on_device):
            assert day(f["device_since"]) == on_device["timestamp"].min().strftime("%d %b %Y")
        if "n_after_2d" in f:
            window = tx["timestamp"].between(t, t + pd.Timedelta(days=2), inclusive="right")
            assert t + pd.Timedelta(days=2) <= case.closed_at
            assert f["n_after_2d"] == (window & (tx["customer_id"] == row["customer_id"])).sum()
        known = pd.notna(row["reported_at"]) and row["reported_at"] <= case.closed_at
        assert (f["source"] is not None) == known
        if known:
            assert f["source"] == row["source"]


def test_every_figure_in_a_summary_is_a_known_fact(tables, facts):
    """Every amount, date, ID and number must be one of the verified facts for that case."""
    for case in tables["cases"].itertuples():
        f, text = facts[case.transaction_id], case.summary
        allowed_ids = {f["customer"], f["device"], f["merchant"]}
        assert set(re.findall(r"[A-Z]{3}_\w+", text)) <= allowed_ids
        text = re.sub(r"[A-Z]{3}_\w+", "", text)
        moments = [f["t"], f["closed"], f["reported"], f["device_since"], f["device_first_seen"]]
        for t in (m for m in moments if m is not None):
            text = text.replace(clock(t), "").replace(day(t), "")
        money = [inr(x) for x in (f["amount"], f["median"], f["max"], 500.0) if x is not None]
        for m in sorted(money, key=len, reverse=True):
            text = text.replace(m, "")
        assert "₹" not in text, text
        if f["ratio"]:
            text = text.replace(f"{f['ratio']:.1f}", "")
        text = re.sub(r"\(\d\) |24 hours|30 days|48 hours|05:00", "", text)
        counts = {v for k, v in f.items() if isinstance(v, (int, np.integer)) and k != "t"}
        if f["reported"] is not None:
            counts.add(f["reported"] // DAY - f["t"] // DAY)
        assert {int(x) for x in re.findall(r"\d+", text)} <= counts, text


def test_summaries_respect_what_was_known_at_closure(tables):
    cases = tables["cases"].merge(tables["fraud_reports"], on="transaction_id", how="left")
    known = cases["reported_at"] <= cases["closed_at"]
    says_none = cases["summary"].str.contains(
        "nobody had reported|No report on file|No fraud report"
    )
    assert (says_none == ~known).all()
    assert (cases["reported_at"] > cases["closed_at"]).any()  # some learn too late
    pattern = "|".join(SOURCE_TEXT.values())
    assert cases.loc[known, "summary"].str.contains(pattern).all()


def test_cases_do_not_reveal_hidden_truth(tables):
    cases = tables["cases"].merge(tables["ground_truth"], on="transaction_id")
    assert (
        not cases["summary"].str.contains("RNG_|ring_id|ground.truth|synthetic", case=False).any()
    )
    assert set(cases["outcome"]) == {"CONFIRMED_FRAUD", "CLEARED", "INCONCLUSIVE"}
    assert cases["summary"].is_unique and cases["is_synthetic"].all()
    fraud = cases[cases["is_fraud"] == 1]
    assert (fraud["typology"] == fraud["fraud_type"]).mean() < 0.9  # inferred, not copied
    assert cases.loc[cases["outcome"] == "CONFIRMED_FRAUD", "is_fraud"].mean() < 1


@pytest.mark.parametrize("size", ["sample", "full"])
def test_dataset_on_disk(size, tables):
    folder = DATA / size
    if not folder.exists():
        pytest.skip(f"data/{size} has not been generated")
    on_disk = validate.load(folder)
    validate.check_integrity(on_disk)
    for name, df in on_disk.items():
        assert list(df.dtypes.astype(str)) == list(tables[name].dtypes.astype(str)), name
    assert on_disk["transactions"]["timestamp"].min() >= pd.Timestamp(PERIOD_START)
