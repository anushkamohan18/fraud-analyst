"""A tiny random dataset that follows the contract. It tests plumbing, not model quality."""

import os
import subprocess
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd
import pytest

START = pd.Timestamp("2025-07-01")


def write_dataset(path, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    old = START - pd.Timedelta(days=100)
    nc, nd, nm = 80, 90, 20
    ids = lambda p, k: [f"{p}{i:04d}" for i in range(k)]
    cities = np.array(["Pune", "Delhi", "Chennai"])
    customers = pd.DataFrame({"customer_id": ids("CUS", nc), "created_at": old,
                              "home_city": rng.choice(cities, nc), "home_state": "X",
                              "segment": rng.choice(["retail", "student"], nc)})
    accounts = pd.DataFrame({"account_id": ids("ACC", nc), "customer_id": customers["customer_id"],
                             "issuer_bank": rng.choice(["Bank A", "Bank B"], nc),
                             "opened_at": old, "account_type": "savings"})
    devices = pd.DataFrame({"device_id": ids("DEV", nd), "device_type": "mobile",
                            "os": rng.choice(["Android", "iOS"], nd), "first_seen_at": old})
    merchants = pd.DataFrame({"merchant_id": ids("MER", nm), "city": "Pune", "onboarded_at": old,
                              "category": rng.choice(["grocery", "travel"], nm)})
    c = rng.integers(0, nc, n)
    fraud = rng.random(n) < 0.06
    method = rng.choice(["UPI", "CARD"], n)
    failed = rng.random(n) < 0.05
    seconds = np.sort(rng.integers(0, 120 * 86400, n))
    tx = pd.DataFrame({
        "transaction_id": [f"TXN{i:06d}" for i in range(n)],
        "timestamp": START + pd.to_timedelta(seconds, unit="s"),
        "customer_id": customers["customer_id"].to_numpy()[c],
        "account_id": accounts["account_id"].to_numpy()[c],
        "device_id": devices["device_id"].to_numpy()[np.where(fraud, 85, c)],
        "ip_id": [f"IP{i:03d}" for i in c], "email_id": [f"EM{i:03d}" for i in c],
        "card_id": [f"CRD{i:03d}" if m == "CARD" else None for i, m in zip(c, method)],
        "merchant_id": merchants["merchant_id"].to_numpy()[rng.integers(0, nm, n)],
        "amount_inr": np.round(rng.lognormal(6, 0.7, n) * np.where(fraud, 3, 1), 2),
        "payment_method": method, "city": customers["home_city"].to_numpy()[c],
        "status": np.where(failed, "FAILED", "SUCCESS"),
        "failure_reason": np.where(failed, "TIMEOUT", None)})
    hit = tx[fraud & (rng.random(n) < 0.9)]
    reports = pd.DataFrame({
        "transaction_id": hit["transaction_id"],
        "reported_at": hit["timestamp"] + pd.to_timedelta(rng.uniform(1, 20, len(hit)), unit="D"),
        "source": "CHARGEBACK"})
    some = hit.head(60)
    cases = pd.DataFrame({
        "case_id": [f"CASE-{i:04d}" for i in range(len(some))],
        "transaction_id": some["transaction_id"].to_numpy(),
        "opened_at": some["timestamp"].to_numpy() + np.timedelta64(1, "D"),
        "closed_at": some["timestamp"].to_numpy() + np.timedelta64(3, "D"),
        "outcome": "CONFIRMED_FRAUD", "typology": "shared_device",
        "summary": [f"Device shared, amount {a:.0f}" for a in some["amount_inr"]],
        "is_synthetic": True})
    truth = pd.DataFrame({"transaction_id": tx["transaction_id"], "is_fraud": fraud.astype(int),
                          "fraud_type": np.where(fraud, "shared_device", None), "ring_id": None})
    for name, frame in {"customers": customers, "accounts": accounts, "devices": devices,
                        "merchants": merchants, "transactions": tx, "fraud_reports": reports,
                        "cases": cases, "ground_truth": truth}.items():
        frame.to_parquet(path / f"{name}.parquet")
    return path


def fake_encoder(texts):
    out = np.zeros((len(texts), 32), dtype="float32")
    for i, text in enumerate(texts):
        for word in text.lower().split():
            out[i, sum(map(ord, word)) % 32] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("data") / "tiny")


@pytest.fixture(scope="session")
def service(dataset, tmp_path_factory):
    from fraud_analyst.cases import build_text_vectors
    from fraud_analyst.service import FraudService

    out = tmp_path_factory.mktemp("artifacts")
    # Its own process, as in real use: training and serving load conflicting OpenMP libraries.
    subprocess.run(
        [sys.executable, "-m", "fraud_analyst.train", "--data", dataset, "--out", out], check=True,
        env={**os.environ, "MLFLOW_TRACKING_URI": f"sqlite:///{out / 'mlflow.db'}"})
    build_text_vectors(dataset, out, fake_encoder)
    return FraudService(dataset, out, encoder=fake_encoder)


@pytest.fixture(autouse=True)
def no_real_spending(tmp_path, monkeypatch):
    from fraud_analyst import spend
    monkeypatch.setattr(spend, "FILE", tmp_path / "spend.json")
