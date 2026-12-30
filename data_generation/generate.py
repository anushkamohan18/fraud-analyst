"""Build the dataset: uv run --no-sync python -m data_generation.generate --size sample|full"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
import uuid
from pathlib import Path

import pandas as pd

from .cases import make_cases
from .config import CITIES, DAY, HOUR, MIN, PERIOD_START, SIZES, T_END
from .fraud import FraudSimulator
from .reports import make_reports
from .validate import check_integrity
from .world import World, generate_legitimate

ROOT = Path(__file__).resolve().parents[1] / "data"
SEED = 42


def to_time(s: pd.Series) -> pd.Series:
    offset = pd.to_timedelta(s.astype("int64"), unit="s").astype("timedelta64[us]")
    return pd.Timestamp(PERIOD_START).as_unit("us") + offset


def frame(rows: list[dict], sort: list[str], times: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in times:
        df[c] = to_time(df[c])
    return df.sort_values(sort, kind="stable", ignore_index=True)


def build(size: str, seed: int = SEED) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Return all tables, plus the evidence behind each case (for tests; never written out)."""
    cfg = SIZES[size]
    w = World(seed, cfg["customers"], cfg["merchants"])
    fraud = FraudSimulator(w, cfg["fraud"])
    for _ in range(cfg["customers"]):
        w.new_customer()
    fraud.plan()
    w.add_shared_devices()
    generate_legitimate(w)
    fraud.run()

    payments = w.payments
    rng = random.Random(seed + 1)  # separate stream, so text changes cannot alter payments
    ids = [w.new_id("TXN") for _ in payments]
    # First sighting: long-known devices keep their date, others appear shortly before first use.
    first_use: dict[str, int] = {}
    for p in payments:
        first_use[p.device.id] = min(p.t, first_use.get(p.device.id, T_END))
    devices = []
    for d in w.devices:
        if d.id not in first_use:
            continue
        lead = rng.randrange(MIN, HOUR) if rng.random() < 0.6 else rng.randrange(HOUR, 10 * DAY)
        seen = first_use[d.id] - lead
        if d.first_seen is not None:
            seen = min(seen, d.first_seen)
        devices.append(
            {"device_id": d.id, "device_type": d.kind, "os": d.os, "first_seen_at": seen}
        )

    order = ["timestamp", "transaction_id"]
    tables = {
        "customers": frame(
            [{"customer_id": c.id, "created_at": c.created, "home_city": c.city,
                  "home_state": CITIES[c.city][0], "segment": c.segment} for c in w.customers],
            ["customer_id"], ["created_at"]),
        "accounts": frame(
            [{"account_id": a.id, "customer_id": c.id, "issuer_bank": a.bank, "opened_at": a.opened,
                  "account_type": a.kind} for c in w.customers for a in c.accounts],
            ["account_id"], ["opened_at"]),
        "devices": frame(devices, ["device_id"], ["first_seen_at"]),
        "merchants": frame(
            [{"merchant_id": m.id, "category": m.category, "city": m.city, "onboarded_at": m.onboarded}
             for m in w.merchants], ["merchant_id"], ["onboarded_at"]),
        "transactions": frame(
            [{"transaction_id": i, "timestamp": p.t, "customer_id": p.customer.id,
                  "account_id": p.account.id, "device_id": p.device.id, "merchant_id": p.merchant.id,
                  "ip_id": p.ip, "email_id": p.email, "card_id": p.card, "amount_inr": p.amount,
                  "payment_method": p.method, "city": p.city,
                  "status": "FAILED" if p.failure else "SUCCESS", "failure_reason": p.failure}
             for i, p in zip(ids, payments)], order, ["timestamp"]),
    }  # fmt: skip
    reports = make_reports(rng, payments)
    tables["fraud_reports"] = frame(
        [{"transaction_id": ids[i], "reported_at": at, "source": s} for i, (at, s, _) in reports.items()],
        ["reported_at", "transaction_id"], ["reported_at"],
    )  # fmt: skip
    # Cases see only the tables above.
    cases, audit = make_cases(
        rng, tables, {ids[i]: g for i, (_, _, g) in reports.items()}, w.new_id
    )
    for c in ("opened_at", "closed_at"):
        cases[c] = to_time(cases[c])
    tables["cases"] = cases.sort_values(["opened_at", "case_id"], ignore_index=True)
    truth = pd.DataFrame(
        [{"transaction_id": i, "is_fraud": int(p.fraud_type is not None), "fraud_type": p.fraud_type,
              "ring_id": p.ring} for i, p in zip(ids, payments)]
    )  # fmt: skip
    tables["ground_truth"] = truth.sort_values("transaction_id", ignore_index=True)
    return tables, audit


def write(tables: dict[str, pd.DataFrame], target: Path, meta: dict) -> None:
    """Write beside the target, then rename, so readers never see a partial dataset."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:8]
    tmp = target.parent / f".{target.name}-{tag}.tmp"
    old = target.parent / f".{target.name}-{tag}.old"
    tmp.mkdir()
    try:
        for name, df in tables.items():
            df.to_parquet(tmp / f"{name}.parquet", index=False)
        (tmp / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        if target.exists():
            target.rename(old)
        tmp.rename(target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if target.exists():
            shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=list(SIZES), default="sample")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=ROOT, help="parent directory of the dataset")
    args = parser.parse_args()
    started = time.time()
    tables, _ = build(args.size, args.seed)
    check_integrity(tables)
    rows = {name: len(df) for name, df in tables.items()}
    write(
        tables,
        args.out / args.size,
        {"synthetic": True, "size": args.size, "seed": args.seed, "rows": rows},
    )
    print(json.dumps(rows, indent=2))
    print(f"wrote {args.out / args.size} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
