"""Investigation notes written only from the visible tables, as they stood at `closed_at`.

This module receives the public DataFrames and nothing else, so hidden labels cannot leak into
the text. Outcomes also come from visible evidence: a case is CONFIRMED_FRAUD only if a fraud
report was on file, so some truly fraudulent payments are CLEARED, as happens in practice.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd

from .config import DAY, HOUR, MIN, PERIOD_START

SOURCE_TEXT = {
    "CUSTOMER_REPORT": "customer report", "CHARGEBACK": "chargeback",
    "BANK_ALERT": "bank alert", "ANALYST_REVIEW": "analyst review report",
}  # fmt: skip


def inr(x: float) -> str:
    """Indian digit grouping: 123456.5 -> ₹1,23,456.50"""
    whole, frac = f"{x:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join([*parts, tail]) + ("" if frac == "00" else f".{frac}")


def plural(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def day(t: int) -> str:
    return (pd.Timestamp(PERIOD_START) + pd.Timedelta(seconds=int(t))).strftime("%d %b %Y")


def clock(t: int) -> str:
    return (pd.Timestamp(PERIOD_START) + pd.Timedelta(seconds=int(t))).strftime("%d %b %Y at %H:%M")


def seconds(s: pd.Series) -> np.ndarray:
    return ((s - pd.Timestamp(PERIOD_START)) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


class Evidence:
    """As-of lookups over the visible tables."""

    def __init__(self, tables: dict[str, pd.DataFrame]):
        tx = tables["transactions"]
        self.t = seconds(tx["timestamp"])
        self.amount = tx["amount_inr"].to_numpy()
        self.col = {
            c: tx[c].astype(object).where(tx[c].notna(), None).tolist()
            for c in tx.columns if c not in ("timestamp", "amount_inr")
        }  # fmt: skip
        self.index: dict[str, dict[str, np.ndarray]] = {}
        for c in ("customer_id", "device_id", "card_id", "merchant_id"):
            self.index[c] = {k: np.sort(v) for k, v in tx.groupby(c).indices.items()}
        customers, merchants = tables["customers"], tables["merchants"]
        self.home = dict(zip(customers["customer_id"], customers["home_city"]))
        self.created = dict(zip(customers["customer_id"], seconds(customers["created_at"])))
        self.category = dict(zip(merchants["merchant_id"], merchants["category"]))
        self.first_seen = dict(
            zip(tables["devices"]["device_id"], seconds(tables["devices"]["first_seen_at"]))
        )
        self.reported = np.full(len(tx), np.iinfo(np.int64).max)
        self.source: dict[int, str] = {}
        position = dict(zip(tx["transaction_id"], range(len(tx))))
        reports = tables["fraud_reports"]
        for tid, at, source in zip(
            reports["transaction_id"], seconds(reports["reported_at"]), reports["source"]
        ):
            self.reported[position[tid]] = at
            self.source[position[tid]] = source

    def before(self, column: str, i: int) -> np.ndarray:
        rows = self.index[column][self.col[column][i]]
        return rows[self.t[rows] < self.t[i]]

    def small_on_card(self, i: int) -> int:
        """Earlier payments under ₹500 on the same card in the previous 24 hours."""
        if self.col["card_id"][i] is None:
            return 0
        rows = self.before("card_id", i)
        rows = rows[self.t[rows] >= self.t[i] - DAY]
        return int((self.amount[rows] < 500).sum())

    def facts(self, i: int, closed: int) -> dict:
        t, col = int(self.t[i]), self.col
        prior = self.before("customer_id", i)
        dev_prior = self.before("device_id", i)
        customer, device, merchant = (
            col[k][i] for k in ("customer_id", "device_id", "merchant_id")
        )
        same_dev = [j for j in prior if col["device_id"][j] == device]
        recent_dev = dev_prior[self.t[dev_prior] >= t - 30 * DAY]
        last_day = prior[self.t[prior] >= t - DAY]
        amounts = self.amount[prior]
        day_of = self.t[prior] % DAY
        merchant_rows = self.index["merchant_id"][merchant]
        merchant_known = merchant_rows[self.t[merchant_rows] < closed]
        merchant_reports = merchant_rows[
            (self.reported[merchant_rows] <= closed) & (merchant_rows != i)
        ]
        dev_rows = self.index["device_id"][device]
        dev_reports = dev_rows[(self.reported[dev_rows] <= closed) & (dev_rows != i)]
        cust_rows = self.index["customer_id"][customer]
        cust_reports = cust_rows[(self.reported[cust_rows] <= closed) & (cust_rows != i)]
        f = {
            "t": t, "closed": closed, "amount": float(self.amount[i]),
            "method": col["payment_method"][i], "city": col["city"][i], "status": col["status"][i],
            "failure": col["failure_reason"][i], "category": self.category[merchant],
            "customer": customer, "device": device, "merchant": merchant,
            "home": self.home[customer], "tenure_days": (t - self.created[customer]) // DAY,
            "device_age_days": (t - self.first_seen[device]) // DAY,
            "device_first_seen": self.first_seen[device],
            "n_prior": len(prior),
            "median": float(np.median(amounts)) if len(prior) else None,
            "max": float(amounts.max()) if len(prior) else None,
            "n_device": len(same_dev),
            "device_since": int(self.t[same_dev[0]]) if same_dev else None,
            "device_customers_30d": len({col["customer_id"][j] for j in recent_dev} | {customer}),
            "n_day": len(last_day),
            "n_day_small": int((self.amount[last_day] < 500).sum()),
            "n_card_small": self.small_on_card(i),
            "n_day_failed": sum(col["status"][j] == "FAILED" for j in last_day),
            "n_city": sum(col["city"][j] == col["city"][i] for j in prior),
            "n_merchant": sum(col["merchant_id"][j] == merchant for j in prior),
            "n_night": int((day_of < 5 * HOUR).sum()),
            "merchant_payments": len(merchant_known),
            "merchant_reports": len(merchant_reports),
            "merchant_reported_customers": len({col["customer_id"][j] for j in merchant_reports}),
            "device_reports": len(dev_reports), "customer_reports": len(cust_reports),
            "reported": int(self.reported[i]) if self.reported[i] <= closed else None,
            "source": self.source[i] if self.reported[i] <= closed else None,
        }  # fmt: skip
        if closed >= t + 2 * DAY:
            later = cust_rows[(self.t[cust_rows] > t) & (self.t[cust_rows] <= t + 2 * DAY)]
            f["n_after_2d"] = len(later)
        f["ratio"] = f["amount"] / f["median"] if f["n_prior"] >= 5 and f["median"] >= 1 else None
        return f


def suspicion(f: dict) -> float:
    """How strongly the visible facts would draw an analyst's attention."""
    s = 0.0
    if f["ratio"]:
        s += min(2.0, max(0.0, math.log2(f["ratio"]) * 0.5))
    if f["n_device"] == 0 and f["n_prior"] >= 5:
        s += 1.6
    if f["city"] != f["home"]:
        s += 0.8 + 0.6 * (f["n_city"] == 0)
    s += min(1.8, 0.4 * max(0, f["n_day"] - 2))
    s += 1.0 * (f["device_customers_30d"] >= 4)
    s += 0.6 * (f["t"] % DAY < 5 * HOUR and f["n_night"] == 0)
    s += 0.7 * (f["tenure_days"] < 30) + 0.4 * (f["n_day_failed"] >= 2)
    s += 0.8 * (f["device_reports"] + f["customer_reports"] > 0)
    return s


def suspected_typology(f: dict) -> str:
    """The pattern the visible evidence best supports. Not taken from the hidden fraud type."""
    if f["n_card_small"] >= 2 and (f["n_day_failed"] or f["amount"] > 2000 or f["n_device"] < 5):
        return "CARD_TESTING"
    if f["device_customers_30d"] >= 4 or (f["device_customers_30d"] >= 2 and f["device_reports"]):
        return "SHARED_DEVICE_RING"
    if f["n_device"] == 0 and f["n_prior"] >= 3:
        return "ACCOUNT_TAKEOVER"
    concentrated = f["merchant_reports"] >= 0.04 * f["merchant_payments"]
    if f["merchant_reported_customers"] >= 3 and concentrated:
        return "MERCHANT_COLLUSION"
    if f["n_device"] and ((f["ratio"] or 0) >= 4 or f["tenure_days"] < 120):
        return "MULE_ACCOUNT"
    return "UNCLASSIFIED"


def benign_typology(f: dict) -> str:
    if f["device_customers_30d"] >= 3:
        return "BENIGN_SHARED_DEVICE"
    if f["city"] != f["home"]:
        return "BENIGN_TRAVEL"
    if f["n_device"] == 0 and f["n_prior"]:
        return "BENIGN_NEW_DEVICE"
    if (f["ratio"] or 0) >= 4:
        return "BENIGN_LARGE_PURCHASE"
    if f["n_day"] >= 3:
        return "BENIGN_PAYMENT_BURST"
    return "NO_PATTERN_FOUND"


def decide(rng: random.Random, f: dict) -> str:
    s = suspicion(f)
    if f["source"] == "ANALYST_REVIEW":
        return "CONFIRMED_FRAUD"
    if f["source"]:
        weights = [90, 7, 3] if s >= 1.5 else [72, 18, 10]
    else:
        weights = [0, 42, 58] if s >= 3 else [0, 12, 88]
    return rng.choices(["CONFIRMED_FRAUD", "INCONCLUSIVE", "CLEARED"], weights)[0]


def findings(rng: random.Random, f: dict, typology: str) -> list[tuple[float, str]]:
    """(weight, sentence) for each statement the evidence supports. Evidence that the typology
    rests on gets a weight of MUST, so a note always shows the basis for its conclusion."""
    say = rng.choice
    out: list[tuple[float, str]] = []
    n = f["n_prior"]
    new_device = MUST if typology in ("ACCOUNT_TAKEOVER", "BENIGN_NEW_DEVICE") else 3
    sharing = MUST if typology in ("SHARED_DEVICE_RING", "BENIGN_SHARED_DEVICE") else 1.6
    place = MUST if typology == "BENIGN_TRAVEL" else 2.2
    size = MUST if typology in ("BENIGN_LARGE_PURCHASE", "MULE_ACCOUNT") else 3
    if n == 0:
        out.append((3, say([
            "This is the first payment on record for the customer, so there is no history to compare against.",
            "No earlier payments on record for this customer; no baseline available."])))  # fmt: skip
    if f["ratio"]:
        r, med = f["ratio"], inr(f["median"])
        if r >= 2:
            out.append((size, say([
                f"Amount is about {r:.1f}x the customer's median of {med} over {n} earlier payments.",
                f"The customer's {n} earlier payments have a median of {med}, so this one is roughly {r:.1f} times the usual size.",
                f"Well above habit: median earlier spend is {med} ({n} payments), this is {r:.1f}x that."])))  # fmt: skip
        elif r >= 0.5:
            out.append((1.6, say([
                f"Amount is in line with the customer's median of {med} across {n} earlier payments.",
                f"Value is ordinary for this customer (median {med}, {n} earlier payments)."])))  # fmt: skip
        else:
            out.append(
                (1.2, f"Amount is below the customer's median of {med} over {n} earlier payments.")
            )
        if f["amount"] > f["max"]:
            out.append((1.5, say([
                f"It is the largest payment on record for the customer; the previous high was {inr(f['max'])}.",
                f"Exceeds the customer's earlier maximum of {inr(f['max'])}."])))  # fmt: skip
    if n and f["n_device"] == 0:
        out.append((new_device, say([
            f"Device {f['device']} had not been used by this customer in any of the {plural(n, 'earlier payment')} on record.",
            "The customer had never paid from this device before.",
            f"New device for the customer: {f['device']} does not appear in their earlier payments."])))  # fmt: skip
    elif f["n_device"]:
        out.append((1.8, say([
            f"The customer had already used this device for {plural(f['n_device'], 'earlier payment')}, starting {day(f['device_since'])}.",
            f"Known device: {plural(f['n_device'], 'earlier payment')} by the same customer since {day(f['device_since'])}."])))  # fmt: skip
    if f["device_age_days"] <= 3:
        out.append(
            (1.5, f"The device was first seen on the platform on {day(f['device_first_seen'])}.")
        )
    k = f["device_customers_30d"]
    if k >= 2:
        out.append((max(sharing, 3 if k >= 4 else 0), say([
            f"{k} different customers paid from this device in the 30 days up to this payment.",
            f"Device shared: {k} customers used it in the preceding 30 days, this one included."])))  # fmt: skip
    elif k == 1:
        out.append((0.7, "No other customer used the device in the 30 days up to this payment."))
    if f["city"] != f["home"]:
        if f["n_city"]:
            out.append(
                (
                    place,
                    f"Made in {f['city']}, away from the home city of {f['home']}, though the customer has {plural(f['n_city'], 'earlier payment')} there.",
                )
            )
        elif n:
            out.append((place, say([
                f"Made in {f['city']}; the customer's home city is {f['home']} and none of their earlier payments were in {f['city']}.",
                f"First payment by this customer in {f['city']} (home city {f['home']})."])))  # fmt: skip
    else:
        out.append((0.9, f"Location matches the customer's home city, {f['home']}."))
    if f["n_card_small"] >= 2:
        out.append((MUST if typology == "CARD_TESTING" else 2, say([
            f"Same card had {f['n_card_small']} earlier payments under ₹500 in the previous 24 hours.",
            f"{f['n_card_small']} payments below ₹500 went through or were tried on this card in the 24 hours before."])))  # fmt: skip
    if f["n_day"] >= 3:
        text = f"{f['n_day']} other payments by the customer in the previous 24 hours"
        if f["n_day_small"] >= 2:
            text += f", {f['n_day_small']} of them under ₹500"
        if f["n_day_failed"]:
            text += f", {f['n_day_failed']} failed"
        out.append((MUST if typology == "BENIGN_PAYMENT_BURST" else 2.4, text + "."))
    elif f["n_day"] == 0:
        out.append((0.6, "No other payments by the customer in the previous 24 hours."))
    if n >= 10 and f["t"] % DAY < 5 * HOUR:
        if f["n_night"] == 0:
            out.append(
                (
                    2.2,
                    f"Paid between midnight and 05:00, which none of the {n} earlier payments were.",
                )
            )
        else:
            out.append(
                (
                    1.8,
                    f"Late-night timing is not unusual here: {f['n_night']} of {n} earlier payments fell between midnight and 05:00.",
                )
            )
    if f["n_merchant"]:
        out.append((1.5, say([
            f"The customer had paid this merchant {plural(f['n_merchant'], 'time')} before.",
            f"Repeat merchant ({plural(f['n_merchant'], 'earlier payment')} by this customer)."])))  # fmt: skip
    elif n:
        out.append((1.1, "First payment by this customer to this merchant."))
    if f["tenure_days"] < 120:
        out.append(
            (
                max(size, 3) if typology == "MULE_ACCOUNT" else 2.2,
                f"Customer profile was {plural(f['tenure_days'], 'day')} old at the time of payment.",
            )
        )
    if f["device_reports"]:
        out.append((2.8, say([
            f"By closure, fraud reports were on file for {plural(f['device_reports'], 'other payment')} from the same device.",
            f"Same device has {plural(f['device_reports'], 'other reported payment')} on file as of closure."])))  # fmt: skip
    if f["customer_reports"]:
        out.append(
            (
                2,
                f"{plural(f['customer_reports'], 'other payment')} by this customer had been reported as fraud by the time of closure.",
            )
        )
    if f["merchant_reports"] >= 2:
        out.append(
            (
                MUST if typology == "MERCHANT_COLLUSION" else 1.8,
                f"Merchant {f['merchant']} had {f['merchant_reports']} other reported payments on file at closure (of {f['merchant_payments']} payments recorded there), from {plural(f['merchant_reported_customers'], 'customer')}.",
            )
        )
    if f.get("n_after_2d") is not None:
        k = f["n_after_2d"]
        out.append(
            (
                0.8,
                f"{'No' if not k else k} further payment{'' if k == 1 else 's'} by the customer in the following 48 hours.",
            )
        )
    return out


MUST = 100.0

CONCLUSIONS = {
    "CARD_TESTING": ["Sequence is consistent with card testing.", "Small payments close together on one card suggest testing."],
    "SHARED_DEVICE_RING": ["Device overlap points to coordinated use of several accounts.", "Pattern fits a group of accounts worked from common devices."],
    "ACCOUNT_TAKEOVER": ["Change of device fits an account takeover pattern.", "Assessed as likely account takeover."],
    "MERCHANT_COLLUSION": ["Concentration of reported payments at the merchant raises a collusion concern.", "Merchant should be looked at alongside this payment."],
    "MULE_ACCOUNT": ["Movement on the account resembles mule activity.", "Assessed as possible pass-through use of the account."],
    "UNCLASSIFIED": ["No specific fraud pattern could be assigned.", "Typology left open."],
    "BENIGN_SHARED_DEVICE": ["Device sharing alone was not treated as evidence of fraud.", "Sharing looks compatible with a household or shop device, though the records cannot prove that."],
    "BENIGN_TRAVEL": ["Location difference alone was not enough to hold the payment.", "Compatible with travel, though the records cannot prove that."],
    "BENIGN_NEW_DEVICE": ["A device change alone was not considered sufficient.", "Compatible with a customer changing or adding a device."],
    "BENIGN_LARGE_PURCHASE": ["Size alone was not considered sufficient.", "Treated as a one-off larger purchase."],
    "BENIGN_PAYMENT_BURST": ["Frequency alone was not considered sufficient.", "Run of payments judged compatible with normal use."],
    "NO_PATTERN_FOUND": ["No pattern of concern stood out.", "No specific indicator was strong enough to act on."],
}  # fmt: skip


def write_summary(rng: random.Random, f: dict, outcome: str, typology: str) -> str:
    say = rng.choice
    amount, category = inr(f["amount"]), f["category"].lower().replace("_", " ")
    method = {"NETBANKING": "netbanking", "CARD": "card", "WALLET": "wallet"}.get(
        f["method"], "UPI"
    )
    failed = f["status"] == "FAILED"
    reason = (f["failure"] or "").lower().replace("_", " ")
    kind = say(["payment", "transaction"])
    opening = say([
        f"Reviewed a {amount} {method} {kind} in the {category} category on {clock(f['t'])}, {f['city']}.",
        f"{amount} by {method}, {category} merchant, {f['city']}, {clock(f['t'])}.",
        f"Case concerns customer {f['customer']}: {method} {kind} of {amount} ({category}) on {clock(f['t'])}.",
        f"Looked into {method} {kind} of {amount} to merchant {f['merchant']} ({category}), {day(f['t'])}.",
    ])  # fmt: skip
    if failed:
        opening += say([f" The attempt failed ({reason}).", f" Status: failed, {reason}."])
    options = findings(rng, f, typology)
    ranked = sorted(options, key=lambda o: -o[0] * rng.uniform(0.55, 1.25))
    chosen = [text for _, text in ranked[: rng.choice([2, 3, 3, 4, 4, 5])]]
    rng.shuffle(chosen)
    if f["source"]:
        gap = f["reported"] // DAY - f["t"] // DAY  # calendar days, as a reader would count
        late = f"{plural(gap, 'day')} after the payment" if gap else "the day of the payment"
        report = say([
            f"A {SOURCE_TEXT[f['source']]} was filed on {day(f['reported'])}, {late}.",
            f"Fraud report on file ({SOURCE_TEXT[f['source']]}, {day(f['reported'])}).",
        ]).replace("A analyst", "An analyst")  # fmt: skip
    else:
        report = say([
            "No fraud report on this payment had been received when the case was closed.",
            "No report on file for this payment as of closure.",
            f"At closure on {day(f['closed'])} nobody had reported this payment.",
        ])  # fmt: skip
    view = say(CONCLUSIONS[typology])
    if outcome == "INCONCLUSIVE":
        view = say([
            "Evidence is mixed and does not settle the question either way.",
            "Records available do not allow a firm conclusion.",
            "Some indicators are unusual but none is decisive.",
        ])  # fmt: skip
    elif outcome == "CLEARED" and f["source"]:
        view = "Despite the report, the record was not considered to support fraud."
    result = {
        "CONFIRMED_FRAUD": ["Closed as confirmed fraud.", "Outcome: confirmed fraud.", "Confirmed on the basis of the report and the record."],
        "CLEARED": ["Closed as cleared.", "Outcome: cleared, no further action recorded.", "Cleared."],
        "INCONCLUSIVE": ["Closed as inconclusive.", "Outcome: inconclusive.", "Left inconclusive; reopen if new information arrives."],
    }[outcome]  # fmt: skip
    style = rng.random()
    if style < 0.2:
        body = " ".join(f"({i}) {s}" for i, s in enumerate([*chosen, report], 1))
        return f"{opening} Findings: {body} {view} {say(result)}"
    if style < 0.35:
        return f"{say(result)} {opening} {' '.join(chosen)} {report} {view}"
    if style < 0.5:
        return f"{opening} {report} {' '.join(chosen)} {view} {say(result)}"
    return f"{opening} {' '.join(chosen)} {report} {view} {say(result)}"


def make_cases(rng: random.Random, tables: dict[str, pd.DataFrame], report_group: dict[str, int],
               new_id) -> tuple[pd.DataFrame, list[dict]]:  # fmt: skip
    """Returns the cases table and, for tests only, the facts behind each case."""
    ev = Evidence(tables)
    tids = ev.col["transaction_id"]
    chosen: list[tuple[int, int, int]] = []
    # Reported payments: usually one case per report, occasionally several.
    seen: set[int] = set()
    n_legit_like = 0
    for i in np.flatnonzero(ev.reported < np.iinfo(np.int64).max).tolist():
        g, source = report_group[tids[i]], ev.source[i]
        p = 0.12 if g in seen else 1.0 if source == "ANALYST_REVIEW" else 0.6
        if rng.random() > p:
            continue
        seen.add(g)
        t, reported = int(ev.t[i]), int(ev.reported[i])
        work = int(1.6 * math.exp(rng.gauss(0, 0.9)) * DAY)
        if source == "ANALYST_REVIEW":  # the review itself produces the report
            opened = t + int((reported - t) * rng.uniform(0.1, 0.8))
            closed = reported + rng.randrange(MIN, 3 * HOUR)
        elif reported - t < 20 * DAY and rng.random() < 0.25:  # already under review
            opened = t + int((reported - t) * rng.uniform(0.1, 0.9))
            closed = reported + rng.randrange(20 * MIN, 5 * DAY)
        else:
            opened = reported + rng.randrange(10 * MIN, 3 * DAY)
            closed = opened + max(30 * MIN, work)
        chosen.append((i, opened, closed))
        n_legit_like += 1
    # Alert-driven reviews of payments nobody had reported when the case closed.
    wanted = round(n_legit_like * 1.05)
    taken = {i for i, _, _ in chosen}
    while wanted:
        i = rng.randrange(len(tids))
        if i in taken:
            continue
        opened = int(ev.t[i]) + rng.randrange(2 * MIN, 36 * HOUR)
        closed = opened + max(20 * MIN, int(1.3 * math.exp(rng.gauss(0, 0.9)) * DAY))
        if ev.reported[i] <= closed:
            continue
        s = suspicion(ev.facts(i, closed))
        if rng.random() < 1 / (1 + math.exp(2.6 * (2.7 - s))):
            chosen.append((i, opened, closed))
            taken.add(i)
            wanted -= 1
    rows, audit = [], []
    for i, opened, closed in chosen:
        f = ev.facts(i, closed)
        outcome = decide(rng, f)
        typology = benign_typology(f) if outcome == "CLEARED" else suspected_typology(f)
        rows.append(
            {"case_id": new_id("CAS"), "transaction_id": tids[i], "opened_at": opened, "closed_at": closed,
                 "outcome": outcome, "typology": typology,
                 "summary": write_summary(rng, f, outcome, typology), "is_synthetic": True}
        )  # fmt: skip
        audit.append(f | {"transaction_id": tids[i]})
    return pd.DataFrame(rows), audit
