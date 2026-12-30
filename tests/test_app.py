import asyncio

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_analyst import report as report_module
from fraud_analyst.api import create_app
from fraud_analyst.data import enrich
from fraud_analyst.features import to_records
from fraud_analyst.train import known_labels, rolling_folds, split_masks


@pytest.fixture(scope="module")
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    def offline(*_, **__):
        raise RuntimeError("offline")
    monkeypatch.setattr(report_module, "llm_draft", offline)


@pytest.fixture
def tid(client):
    page = client.get("/api/transactions?limit=1&flagged_only=false").json()
    return page["items"][0]["transaction_id"]


def test_labels_respect_the_build_date():
    tx = pd.DataFrame({"transaction_id": ["a", "b", "c"]})
    reports = pd.DataFrame({"transaction_id": ["a", "b"],
                            "reported_at": pd.to_datetime(["2025-01-01", "2025-03-01"])})
    cases = pd.DataFrame({"transaction_id": ["a", "b"], "outcome": ["CLEARED", "CONFIRMED_FRAUD"],
                          "closed_at": pd.to_datetime(["2025-02-10", "2025-03-02"])})
    label = lambda day: known_labels(tx, reports, cases, pd.Timestamp(day)).tolist()
    assert label("2025-02-01") == [1, 0, 0]
    assert label("2025-04-01") == [0, 1, 0]  # the report about "a" has been cleared since


def test_folds_never_reach_the_test_period_or_look_ahead(service):
    ts = service.tables.transactions["timestamp"]
    masks, dates = split_masks(ts)
    for built, seen, scored in rolling_folds(ts, dates):
        assert ts[seen].max() < built <= ts[scored].min()
        assert not (scored & masks["test"]).any()


def test_flagging_rule(service):
    model = service.model
    p, amount = service.scored["fraud_probability"], service.scored["amount_inr"]
    assert not any(model.flag(0.0, 1e6, rule) for rule in model.rules)
    assert (model.flag(p, amount, "precise") <= model.flag(p, amount, "balanced")).all()
    likely = model.rules["balanced"].min_probability
    assert model.flag(likely, 1.0)  # likely fraud is reviewed even when tiny
    flagged = service.scored["flagged"]
    again = model.flag(service.scored["fraud_probability"], service.scored["amount_inr"])
    assert (flagged == again).all()


def test_read_endpoints(client, tid):
    for path in ("/", "/health", "/model_metrics", "/api/overview", "/api/banks",
                 f"/api/transactions/{tid}", f"/api/transactions/{tid}/network"):
        assert client.get(path).status_code == 200, path
    assert client.get("/api/transactions/NOPE").status_code == 404


def test_shap_adds_up_to_the_model_output(service, client, tid):
    e = client.get(f"/explain_transaction/{tid}").json()
    margin = e["base_value"] + sum(c["shap"] for c in e["contributions"])
    slope, intercept = service.model.calibration
    p = 1 / (1 + np.exp(-(slope * margin + intercept)))
    assert p == pytest.approx(service.scored.loc[tid, "fraud_probability"], abs=1e-6)


def test_similar_cases_were_closed_first(service, tid):
    when = service.scored.loc[tid, "timestamp"]
    for cases in (service.get_similar_cases(tid, 5),
                  service.search_case_notes(tid, "shared device", 5)):
        assert cases and all(pd.Timestamp(c["closed_at"]) < when for c in cases)


def test_report_and_decision(client, tid):
    report = client.post(f"/api/transactions/{tid}/report").json()
    assert report["source"] == "template" and report["evidence"] and not report["withheld"]
    saved = client.post(f"/api/transactions/{tid}/decision",
                        json={"action": "ESCALATE", "note": "check"}).json()
    assert saved[0]["action"] == "ESCALATE"
    assert client.post(f"/api/transactions/{tid}/decision",
                       json={"action": "DELETE"}).status_code == 422


def test_score_a_new_payment(service, client):
    row = service.tables.transactions.iloc[-1]
    body = {k: row[k] for k in ("account_id", "device_id", "merchant_id", "ip_id", "email_id",
                                "payment_method", "city")} | {"amount_inr": 5000}
    first, second = (client.post("/score_transaction", json=body) for _ in range(2))
    assert first.status_code == 200, first.text
    assert first.json() == second.json()
    assert client.post("/score_transaction", json={**body, "amount_inr": -1}).status_code == 422
    assert client.post("/score_transaction", json={**body, "device_id": "X"}).status_code == 404
    old = {**body, "timestamp": "2020-01-01T00:00:00"}
    assert client.post("/score_transaction", json=old).status_code == 422


def test_live_scoring_builds_the_same_record_as_training(service, monkeypatch):
    """The fast single-payment lookup must agree with the join used for training."""
    row = service.tables.transactions.iloc[-1]
    expected = next(iter(to_records(enrich(service.tables, service.tables.transactions.tail(1)))))
    seen = {}
    real = service.state.peek
    monkeypatch.setattr(service.state, "peek", lambda r: seen.update(r) or real(r))
    keys = ("account_id", "device_id", "merchant_id", "ip_id", "email_id", "card_id",
            "amount_inr", "payment_method", "city")
    service.score_transaction({k: row[k] for k in keys})
    skip = {"t", "transaction_id", "status", "card_id"}
    assert {k: seen[k] for k in expected.keys() - skip} == {
        k: v for k, v in expected.items() if k not in skip}
    assert seen["t"] == expected["t"] + 1


def test_mcp_tools_are_read_only():
    from fraud_analyst.mcp_server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert "explain_transaction" in names
    assert not any(w in n for n in names for w in ("decision", "block", "update", "delete"))
