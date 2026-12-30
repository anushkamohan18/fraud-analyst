"""Everything the API, dashboard and MCP server can do. All of it is read-only except
`record_decision`, which is a human action and is not exposed over MCP."""

import json
import sqlite3
import threading
import time
from collections import deque
from functools import cached_property, lru_cache
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd

from fraud_analyst.cases import CaseIndex, FastEmbedEncoder
from fraud_analyst.config import ARTIFACTS, DATA_DIR
from fraud_analyst.data import load_tables
from fraud_analyst.evidence import Evidence, build_evidence, describe
from fraud_analyst.features import ENTITY_TIMES
from fraud_analyst.model import clean
from fraud_analyst.report import Report, write_report

DETAIL = ["transaction_id", "timestamp", "amount_inr", "payment_method", "city", "status",
          "failure_reason", "customer_id", "account_id", "device_id", "ip_id", "card_id",
          "merchant_id", "merchant_category", "issuer_bank", "device_type", "device_os",
          "customer_home_city"]
ACTIONS = ("ALLOW", "ESCALATE", "BLOCK")


class NotFound(LookupError):
    pass


def _epoch(when: pd.Timestamp) -> float:
    return (when - pd.Timestamp(0)).total_seconds()


def _entity_attributes(tables) -> dict[str, dict]:
    """Entity attributes keyed by ID, named as in `data.enrich`, for fast single lookups."""
    specs = {
        "account_id": (tables.accounts, {"customer_id": "customer_id",
                                         "opened_at": "account_opened_at"}),
        "customer_id": (tables.customers, {"created_at": "customer_created_at",
                                           "home_city": "customer_home_city",
                                           "segment": "customer_segment"}),
        "device_id": (tables.devices, {"device_type": "device_type", "os": "device_os",
                                       "first_seen_at": "device_first_seen_at"}),
        "merchant_id": (tables.merchants, {"category": "merchant_category",
                                           "onboarded_at": "merchant_onboarded_at"}),
    }
    return {key: table.set_index(key)[list(names)].rename(columns=names).to_dict("index")
            for key, (table, names) in specs.items()}


class FraudService:
    def __init__(self, data_dir: Path = DATA_DIR, artifacts: Path = ARTIFACTS, encoder=None):
        self.artifacts = Path(artifacts)
        self.tables = load_tables(data_dir)
        self.model = joblib.load(self.artifacts / "model.joblib")
        self.state = joblib.load(self.artifacts / "state.joblib")
        self.metrics = json.loads((self.artifacts / "metrics.json").read_text())
        scored = pd.read_parquet(self.artifacts / "scored.parquet")
        scored = scored.rename(columns={"account_issuer_bank": "issuer_bank"})
        self.scored = scored.set_index("transaction_id", drop=False).rename_axis(None)
        self.features = pd.read_parquet(self.artifacts / "features.parquet")
        self._encoder = encoder
        self._entities = _entity_attributes(self.tables)
        self._next_time = self.tables.transactions["timestamp"].iloc[-1] + pd.Timedelta(seconds=1)
        self._lock = threading.Lock()
        self.latency_ms: deque = deque(maxlen=1000)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS decisions (id INTEGER PRIMARY KEY, "
                       "transaction_id TEXT, action TEXT, note TEXT, decided_at TEXT)")
        self._report = lru_cache(maxsize=256)(self._write_report)

    def _db(self):
        return sqlite3.connect(self.artifacts / "decisions.db")

    @cached_property
    def reason_index(self) -> CaseIndex:
        """Cases by the SHAP vector of the payment they investigated."""
        features = pd.read_parquet(self.artifacts / "case_features.parquet")
        return CaseIndex(self.tables.cases, self.model.contributions(features))

    @cached_property
    def text_index(self) -> CaseIndex | None:
        """Cases by the wording of their notes. Optional: built by `fraud_analyst.cases`."""
        path = self.artifacts / "case_vectors.npy"
        return CaseIndex(self.tables.cases, np.load(path)) if path.exists() else None

    @cached_property
    def encoder(self):
        return self._encoder or FastEmbedEncoder(self.artifacts / "embedding_model")

    def _row(self, transaction_id: str) -> pd.Series:
        if transaction_id not in self.scored.index:
            raise NotFound(f"No scored transaction {transaction_id}")
        return self.scored.loc[transaction_id]

    def _verdict(self, p: float, amount: float) -> dict:
        return {"fraud_probability": round(float(p), 4), "risk_level": self.model.risk_level(p, amount),
                "requires_review": bool(self.model.flag(p, amount)),
                "expected_saving": round(float(self.model.saving(p, amount)), 2),
                "model_version": self.model.version}

    def score_transaction(self, payment: dict) -> dict:
        """Score a new payment against the latest history. Does not store it."""
        started = time.perf_counter()
        row = {**payment, "transaction_id": "NEW", "status": "SUCCESS"}
        for key in ("account_id", "customer_id", "device_id", "merchant_id"):
            attributes = self._entities[key].get(row[key])  # the account supplies customer_id
            if attributes is None:
                raise NotFound(f"Unknown {key} {row[key]}")
            row.update(attributes)
        when = pd.Timestamp(payment.get("timestamp") or self._next_time)
        if when < self._next_time:
            raise ValueError(f"timestamp must be at or after {self._next_time.isoformat()}")
        record = {**row, "t": _epoch(when), **{c: _epoch(row[c]) for c in ENTITY_TIMES}}
        features = pd.DataFrame([self.state.peek(record)])
        p = float(self.model.predict(features)[0])
        top = self.model.explain(features)[0]["contributions"][:5]
        self.latency_ms.append((time.perf_counter() - started) * 1000)
        return {**self._verdict(p, payment["amount_inr"]), "scored_at": when.isoformat(),
                "top_factors": [self._factor(c) for c in top]}

    @staticmethod
    def _factor(c: dict) -> dict:
        return {**c, "description": describe(c["feature"], c["value"])}

    def get_transaction_details(self, transaction_id: str) -> dict:
        row = self._row(transaction_id)
        return {**{k: clean(row[k]) for k in DETAIL}, **self._verdict(row["fraud_probability"], row["amount_inr"]),
                "decisions": self.decisions(transaction_id)}

    def explain_transaction(self, transaction_id: str) -> dict:
        self._row(transaction_id)
        e = self.model.explain(self.features.loc[[transaction_id]])[0]
        return {"transaction_id": transaction_id, "unit": "log-odds before calibration",
                "base_value": e["base_value"],
                "contributions": [self._factor(c) for c in e["contributions"]]}

    def get_similar_cases(self, transaction_id: str, k: int = 3) -> list[dict]:
        """Past cases flagged for similar reasons, closed before this payment was made."""
        row = self._row(transaction_id)
        vector = self.model.contributions(self.features.loc[[transaction_id]])
        with self._lock:
            return self.reason_index.search(vector, row["timestamp"], k)

    def search_case_notes(self, transaction_id: str, question: str, k: int = 2) -> list[dict]:
        """Past cases whose notes resemble a question, closed before this payment was made."""
        row = self._row(transaction_id)
        with self._lock:
            if self.text_index is None:
                return []
            return self.text_index.search(self.encoder([question]), row["timestamp"], k)

    def report(self, transaction_id: str, question: str | None = None) -> Report:
        report = self._report(transaction_id, question)
        if report.source == "template":  # retry the language model next time
            self._report.cache_clear()
        return report

    def _write_report(self, transaction_id: str, question: str | None) -> Report:
        return write_report(self.evidence(transaction_id, question), question)

    def evidence(self, transaction_id: str, question: str | None = None) -> list[Evidence]:
        row = self._row(transaction_id)
        contributions = self.explain_transaction(transaction_id)["contributions"]
        cases = self.get_similar_cases(transaction_id)
        if question:
            seen = {c["case_id"] for c in cases}
            cases += [c for c in self.search_case_notes(transaction_id, question)
                      if c["case_id"] not in seen]
        return build_evidence(row.to_dict(), float(row["fraud_probability"]),
                              bool(row["flagged"]), contributions, cases)

    def network(self, transaction_id: str, days: int = 30, limit: int = 40) -> dict:
        """Customers connected through a shared device, IP or card in the days before a payment."""
        row = self._row(transaction_id)
        tx, end = self.tables.transactions, row["timestamp"]
        recent = tx[(tx["timestamp"] < end) & (tx["timestamp"] >= end - pd.Timedelta(days=days))]
        reports = self.tables.fraud_reports
        reported = set(reports.loc[reports["reported_at"] < end, "transaction_id"])
        flagged = set(
            self.tables.transactions.loc[tx["transaction_id"].isin(reported), "customer_id"])
        kinds = [("device_id", "device"), ("ip_id", "ip"), ("card_id", "card")]
        graph = nx.Graph()
        centre = row["customer_id"]
        graph.add_node(centre, kind="customer")
        for column, kind in kinds:
            if pd.isna(row[column]):
                continue
            graph.add_node(row[column], kind=kind)
            graph.add_edge(centre, row[column])
            for other in recent.loc[recent[column] == row[column], "customer_id"].unique():
                graph.add_node(other, kind="customer")
                graph.add_edge(other, row[column])
        total = sum(1 for _, d in graph.nodes(data=True) if d["kind"] == "customer")
        others = [n for n, d in graph.nodes(data=True) if d["kind"] == "customer" and n != centre]
        others.sort(key=lambda n: (n not in flagged, -graph.degree(n), n))
        graph.remove_nodes_from(others[limit:])
        layout = nx.spring_layout(graph, seed=3)
        return {
            "days": days, "customers_total": total,
            "nodes": [{"id": n, "kind": d["kind"], "centre": n == centre,
                       "reported": n in flagged, "x": float(layout[n][0]),
                       "y": float(layout[n][1])} for n, d in graph.nodes(data=True)],
            "edges": [{"source": a, "target": b} for a, b in graph.edges],
        }

    def success_rate_by_bank(self) -> list[dict]:
        """Payment success by (fictional) issuing bank over the scored period."""
        g = self.scored.assign(ok=self.scored["status"] == "SUCCESS").groupby("issuer_bank")["ok"]
        rates = g.agg(["size", "mean"]).sort_values("mean")
        return [{"bank": b, "payments": int(r["size"]), "success_rate": round(float(r["mean"]), 4)}
                for b, r in rates.iterrows()]

    def queue(self, limit: int = 50, offset: int = 0, search: str = "",
              flagged_only: bool = True) -> dict:
        rows = self.scored
        if search:
            rows = rows[rows["transaction_id"].str.contains(search, case=False, regex=False)]
        elif flagged_only:
            rows = rows[rows["flagged"]]
        rows = rows.sort_values(["expected_saving", "transaction_id"], ascending=[False, True])
        page = rows.iloc[offset:offset + limit]
        columns = ["transaction_id", "timestamp", "amount_inr", "payment_method",
                   "merchant_category", "city", "fraud_probability", "expected_saving"]
        return {"total": len(rows), "items": [
            {**{c: clean(r[c]) for c in columns},
             "risk_level": self.model.risk_level(r["fraud_probability"], r["amount_inr"])}
            for r in page.to_dict("records")]}

    def overview(self) -> dict:
        s = self.scored
        flagged = s["flagged"]
        daily = (pd.DataFrame({"day": s["timestamp"].dt.strftime("%Y-%m-%d"), "flagged": flagged})
                 .groupby("day")["flagged"].agg(["size", "sum"]))
        edges = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
        counts = pd.cut(s["fraud_probability"], edges, include_lowest=True).value_counts(sort=False)
        served = next(m for m in self.metrics["models"]
                      if m["name"] == self.metrics["served_model"])
        return {
            "transactions": len(s), "flagged": int(flagged.sum()),
            "value_flagged": float(s.loc[flagged, "amount_inr"].sum()),
            "recall": served["test"]["recall"],
            "precision": served["test"]["precision"],
            "fraud_value_captured": served["test"]["fraud_value_captured"],
            "false_positive_rate": served["test"]["false_positive_rate"],
            "daily": [{"day": d, "payments": int(r["size"]), "flagged": int(r["sum"])}
                      for d, r in daily.iterrows()],
            "risk_distribution": [
                {"range": f"{a:.0%}–{b:.0%}", "payments": int(n)}
                for a, b, n in zip(edges, edges[1:], counts, strict=False)],
        }

    def performance(self) -> dict:
        latency = None
        if self.latency_ms:
            p50, p95 = np.percentile(self.latency_ms, [50, 95])
            latency = {"requests": len(self.latency_ms), "p50": float(p50), "p95": float(p95)}
        return {**self.metrics, "scoring_latency_ms": latency}

    def record_decision(self, transaction_id: str, action: str, note: str) -> list[dict]:
        self._row(transaction_id)
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}")
        with self._db() as db:
            db.execute(
                "INSERT INTO decisions (transaction_id, action, note, decided_at) VALUES (?,?,?,?)",
                (transaction_id, action, note, pd.Timestamp.now("UTC").isoformat()))
        return self.decisions(transaction_id)

    def decisions(self, transaction_id: str) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT action, note, decided_at FROM decisions "
                              "WHERE transaction_id = ? ORDER BY id DESC", (transaction_id,))
            return [dict(zip(("action", "note", "decided_at"), r, strict=True)) for r in rows]
