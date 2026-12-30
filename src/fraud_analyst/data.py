"""Load the tables described in docs/DATA_CONTRACT.md."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

VISIBLE = ("customers", "accounts", "devices", "merchants", "transactions", "fraud_reports", "cases")


@dataclass
class Tables:
    customers: pd.DataFrame
    accounts: pd.DataFrame
    devices: pd.DataFrame
    merchants: pd.DataFrame
    transactions: pd.DataFrame
    fraud_reports: pd.DataFrame
    cases: pd.DataFrame


def load_tables(path: Path) -> Tables:
    """Load everything the model and application may see. Ground truth is deliberately excluded."""
    tables = Tables(**{name: pd.read_parquet(Path(path) / f"{name}.parquet") for name in VISIBLE})
    tables.transactions = tables.transactions.sort_values(
        ["timestamp", "transaction_id"], ignore_index=True
    )
    return tables


def load_ground_truth(path: Path) -> pd.DataFrame:
    """Evaluation only."""
    return pd.read_parquet(Path(path) / "ground_truth.parquet")


def enrich(tables: Tables, transactions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join static entity attributes onto transactions, preserving row order."""
    tx = tables.transactions if transactions is None else transactions
    joins = [
        (tables.customers, "customer_id", ["created_at", "home_city", "segment"], "customer_"),
        (tables.accounts, "account_id", ["opened_at", "issuer_bank", "account_type"], "account_"),
        (tables.devices, "device_id", ["device_type", "os", "first_seen_at"], "device_"),
        (tables.merchants, "merchant_id", ["category", "onboarded_at"], "merchant_"),
    ]
    for table, key, columns, prefix in joins:
        names = {c: c if c.startswith(prefix) else prefix + c for c in columns}
        tx = tx.merge(
            table[[key, *columns]].rename(columns=names), on=key, how="left", validate="many_to_one"
        )
    return tx
