"""Point-in-time features.

`FeatureState` replays payments in time order. For a payment at time t it uses only payments
strictly before t and fraud reports received strictly before t. Training and live scoring share
this class, so there is no separate implementation to drift out of step.
"""

import math
from collections import Counter, defaultdict, deque
from collections.abc import Iterable

import numpy as np
import pandas as pd

from fraud_analyst.data import Tables, enrich

HOUR, DAY = 3600.0, 86400.0
CATEGORICAL = ["payment_method", "device_type", "device_os", "merchant_category", "customer_segment"]

BASIC = [
    "amount", "hour", "day_of_week", "is_night", *CATEGORICAL,
    "customer_age_days", "account_age_days", "device_age_days", "merchant_age_days",
]
BEHAVIOURAL = [
    "cust_txn_count", "cust_avg_amount", "amount_to_cust_avg", "amount_zscore",
    "secs_since_last", "cust_txns_1h", "cust_txns_24h", "cust_amount_24h", "cust_failed_24h",
    "cust_small_txns_24h", "new_device_for_cust", "new_merchant_for_cust", "city_is_home",
    "new_city_for_cust", "hour_familiarity", "merchant_txns_1h", "merchant_txns_24h",
    "amount_to_merchant_avg", "device_txns_1h", "device_txns_24h",
]
GRAPH = [
    "device_customers_ever", "device_customers_7d", "ip_customers_7d", "email_customers_ever",
    "card_customers_ever", "cust_devices_ever", "cust_devices_7d", "cust_ips_7d",
    "device_reports_known", "ip_reports_known", "merchant_reports_known", "merchant_report_rate",
    "cust_reports_known", "neighbours_reported", "component_customers",
]
CONTEXT = [
    # Is this payment new territory for the customer?
    "new_ip_for_cust", "new_email_for_cust", "new_card_for_cust", "new_category_for_cust",
    "new_method_for_cust", "novelty_count", "cust_device_tenure_days", "cust_ip_tenure_days",
    # Is the amount unusual, on a scale that suits skewed spending?
    "log_amount_zscore", "amount_to_cust_max", "amount_to_category_typical", "is_round_amount",
    "cust_spend_24h_to_daily", "cust_merchants_24h",
    # Is the merchant behaving unlike itself?
    "merchant_surge_7d", "merchant_customers_7d", "merchant_new_customer_share_7d",
    "merchant_amount_shift_7d", "merchant_novelty_7d", "cust_txns_at_merchant_7d",
    # Is the device or card being worked through?
    "device_failed_24h", "device_cards_7d", "device_new_customers_7d", "card_txns_24h",
    # How fresh are the fraud reports nearby?
    "merchant_reports_30d", "device_reports_30d", "ip_reports_30d", "cust_reports_30d",
    "email_reports_known", "card_reports_known", "days_since_merchant_report",
    "days_since_cust_report", "merchant_reported_customers_7d", "cust_reported_merchants_7d",
]
FEATURE_SETS = {
    "basic": BASIC,
    "behavioural": BASIC + BEHAVIOURAL,
    "graph": BASIC + BEHAVIOURAL + GRAPH,
    "context": BASIC + BEHAVIOURAL + GRAPH + CONTEXT,
}
INPUT_COLUMNS = [
    "transaction_id", "timestamp", "customer_id", "device_id", "merchant_id", "ip_id", "email_id",
    "card_id", "amount_inr", "payment_method", "city", "status", "customer_created_at",
    "customer_home_city", "customer_segment", "account_opened_at", "device_type", "device_os",
    "device_first_seen_at", "merchant_category", "merchant_onboarded_at",
]
SMALL_AMOUNT = 200.0


class Window:
    """Events for one entity over the last seven days, plus lifetime totals."""

    __slots__ = ("events", "first", "largest", "log_sq", "log_total", "n", "sq", "total")

    def __init__(self):
        self.events: deque = deque()  # (time, amount, failed, partner)
        self.n, self.total, self.sq = 0, 0.0, 0.0
        self.log_total, self.log_sq, self.largest, self.first = 0.0, 0.0, 0.0, None

    def add(self, t, amount, failed, partner):
        self.events.append((t, amount, failed, partner))
        while self.events and self.events[0][0] < t - 7 * DAY:
            self.events.popleft()
        self.n += 1
        self.total += amount
        self.sq += amount * amount
        self.log_total += math.log(amount)
        self.log_sq += math.log(amount) ** 2
        self.largest = max(self.largest, amount)
        if self.first is None:
            self.first = t

    def since(self, start) -> list:
        out = []
        for event in reversed(self.events):
            if event[0] < start:
                break
            out.append(event)
        return out

    @property
    def mean(self):
        return self.total / self.n if self.n else math.nan

    @property
    def std(self):
        if self.n < 3:
            return math.nan
        return math.sqrt(max(self.sq / self.n - self.mean**2, 0.0))


    def log_zscore(self, amount) -> float:
        """Distance from the usual amount in log terms, shrunk while history is short."""
        if not self.n:
            return math.nan
        mean = self.log_total / self.n
        variance = max(self.log_sq / self.n - mean**2, 0.0)
        return (math.log(amount) - mean) / math.sqrt((variance * self.n + 5) / (self.n + 5))


class FeatureState:
    def __init__(self, fraud_reports: pd.DataFrame | None = None):
        self.windows = {k: defaultdict(Window) for k in ("customer", "device", "merchant", "ip", "card", "category")}
        self.links = {
            k: defaultdict(set)
            for k in ("device_customers", "ip_customers", "email_customers", "card_customers",
                      "customer_devices", "customer_merchants", "customer_cities")
        }
        self.hours = defaultdict(Counter)
        self.first_use: dict = {}  # (customer, kind, value) -> time first used together
        kinds = ("customer", "device", "merchant", "ip", "email", "card")
        self.reports = {k: Counter() for k in kinds}
        self.report_times = {k: defaultdict(list) for k in kinds}
        self.parent: dict = {}
        self.size: dict = {}
        self.pending: list = []  # payments at the current timestamp, not yet part of history
        self.now = -math.inf
        self.entities: dict = {}  # transaction id -> entities, held until its report arrives
        self.awaiting: list = []
        self.cursor = 0
        if fraud_reports is not None and len(fraud_reports):
            ordered = fraud_reports.sort_values("reported_at")
            self.awaiting = list(
                zip(_seconds(ordered["reported_at"]), ordered["transaction_id"], strict=True)
            )
        self.reported_ids = {tid for _, tid in self.awaiting}

    # Connected components over customers that share a device.
    def _find(self, node):
        root = node
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(node, node) != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def _union(self, a, b):
        a, b = self._find(a), self._find(b)
        if a != b:
            if self.size.get(a, 1) < self.size.get(b, 1):
                a, b = b, a
            self.parent[b] = a
            self.size[a] = self.size.get(a, 1) + self.size.get(b, 1)

    def _advance(self, t: float) -> None:
        if t < self.now:
            raise ValueError("payments must be scored in time order")
        if t > self.now:
            for row in self.pending:
                self._absorb(row)
            self.pending.clear()
            self.now = t
        while self.cursor < len(self.awaiting) and self.awaiting[self.cursor][0] < t:
            reported_at, transaction_id = self.awaiting[self.cursor]
            entities = self.entities.pop(transaction_id, None)
            for kind, value in (entities or {}).items():
                self.reports[kind][value] += 1
                self.report_times[kind][value].append(reported_at)
            self.cursor += 1

    def _absorb(self, r: dict) -> None:
        t, amount, failed = r["t"], r["amount_inr"], r["status"] == "FAILED"
        cust, device, merchant, ip = (
            r["customer_id"], r["device_id"], r["merchant_id"], r["ip_id"])
        card = r["card_id"] if isinstance(r["card_id"], str) else None
        new = self._new(r)
        is_new_customer = merchant not in self.links["customer_merchants"][cust]
        z = self.windows["customer"][cust].log_zscore(amount)
        joined = cust not in self.links["device_customers"][device]
        for kind, value in self._uses(r):
            self.first_use.setdefault((cust, kind, value), t)
        self.windows["customer"][cust].add(t, amount, failed, (device, ip, merchant))
        self.windows["device"][device].add(t, amount, failed, (cust, card, joined))
        self.windows["ip"][ip].add(t, amount, failed, cust)
        self.windows["merchant"][merchant].add(
            t, amount, failed, (cust, is_new_customer, 0.0 if math.isnan(z) else z, sum(new)))
        self.windows["category"][r["merchant_category"]].add(t, amount, failed, None)
        if card:
            self.windows["card"][card].add(t, amount, failed, None)
        known = self.links["device_customers"][device]
        if known and cust not in known:
            self._union(cust, next(iter(known)))
        known.add(cust)
        self.links["ip_customers"][ip].add(cust)
        self.links["email_customers"][r["email_id"]].add(cust)
        if isinstance(r["card_id"], str):
            self.links["card_customers"][r["card_id"]].add(cust)
        self.links["customer_devices"][cust].add(device)
        self.links["customer_merchants"][cust].add(merchant)
        self.links["customer_cities"][cust].add(r["city"])
        self.hours[cust][int(t % DAY // HOUR)] += 1
        if r["transaction_id"] in self.reported_ids:
            self.entities[r["transaction_id"]] = {
                "customer": cust, "device": device, "merchant": merchant, "ip": ip,
                "email": r["email_id"], **({"card": card} if card else {})}

    @staticmethod
    def _uses(r: dict) -> list[tuple]:
        uses = [("ip", r["ip_id"]), ("email", r["email_id"]), ("device", r["device_id"]),
                ("category", r["merchant_category"]), ("method", r["payment_method"])]
        return [*uses, ("card", r["card_id"])] if isinstance(r["card_id"], str) else uses

    def _new(self, r: dict) -> list[int]:
        """Which of IP, email, device, category, method and card the customer never used before."""
        cust = r["customer_id"]
        flags = [int((cust, kind, value) not in self.first_use) for kind, value in self._uses(r)]
        return flags if len(flags) == 6 else [*flags, 0]

    def _recent_reports(self, kind: str, value, t: float, days: int = 30) -> int:
        times = self.report_times[kind].get(value, ())
        return sum(x >= t - days * DAY for x in times)

    def _since_report(self, kind: str, value, t: float) -> float:
        times = self.report_times[kind].get(value)
        return (t - times[-1]) / DAY if times else math.nan

    def finish(self) -> None:
        """Fold in the last payments once the replay is over, ready for `peek`."""
        self._advance(math.nextafter(self.now, math.inf))

    def peek(self, r: dict) -> dict:
        """Features for a hypothetical later payment, leaving the state untouched."""
        if self.pending or r["t"] < self.now:
            raise ValueError("peek needs a finished state and a payment after the last one")
        return self._features(r)

    def compute(self, r: dict) -> dict:
        """Features for the next payment in time order, without adding it to history."""
        self._advance(r["t"])
        return self._features(r)

    def _features(self, r: dict) -> dict:
        t, amount = r["t"], r["amount_inr"]
        cust, device, merchant, ip = (
            r["customer_id"], r["device_id"], r["merchant_id"], r["ip_id"])
        windows, links, reports = self.windows, self.links, self.reports
        empty, none = Window(), frozenset()
        c = windows["customer"].get(cust, empty)
        d = windows["device"].get(device, empty)
        m = windows["merchant"].get(merchant, empty)
        c7, d7 = c.since(t - 7 * DAY), d.since(t - 7 * DAY)
        c24 = [e for e in c7 if e[0] >= t - DAY]
        hour = int(t % DAY // HOUR)
        hours = self.hours.get(cust, {})
        near = sum(hours.get((hour + k) % 24, 0) for k in (-2, -1, 0, 1, 2))
        std = c.std
        card = r["card_id"] if isinstance(r["card_id"], str) else None
        m7 = m.since(t - 7 * DAY)
        cat = windows["category"].get(r["merchant_category"], empty)
        new_ip, new_email, _, new_category, new_method, new_card = new = self._new(r)
        device_first = self.first_use.get((cust, "device", device))
        ip_first = self.first_use.get((cust, "ip", ip))
        merchant_weeks = max((t - m.first) / (7 * DAY), 1.0) if m.n else math.nan
        cust_days = max((t - c.first) / DAY, 7.0) if c.n else math.nan
        merchant_customers = {e[3][0] for e in m7}
        cust_merchants = {e[3][2] for e in c7}
        neighbours = links["device_customers"].get(device, none) | (
            links["ip_customers"].get(ip, none)
        )
        return {
            "amount": amount,
            "hour": hour,
            "day_of_week": int((t // DAY + 3) % 7),
            "is_night": int(hour < 6),
            "payment_method": r["payment_method"],
            "device_type": r["device_type"],
            "device_os": r["device_os"],
            "merchant_category": r["merchant_category"],
            "customer_segment": r["customer_segment"],
            "customer_age_days": (t - r["customer_created_at"]) / DAY,
            "account_age_days": (t - r["account_opened_at"]) / DAY,
            "device_age_days": (t - r["device_first_seen_at"]) / DAY,
            "merchant_age_days": (t - r["merchant_onboarded_at"]) / DAY,
            "cust_txn_count": c.n,
            "cust_avg_amount": c.mean,
            "amount_to_cust_avg": amount / c.mean if c.n else math.nan,
            "amount_zscore": (amount - c.mean) / std if std and std > 0 else math.nan,
            "secs_since_last": t - c.events[-1][0] if c.events else math.nan,
            "cust_txns_1h": sum(e[0] >= t - HOUR for e in c24),
            "cust_txns_24h": len(c24),
            "cust_amount_24h": sum(e[1] for e in c24),
            "cust_failed_24h": sum(e[2] for e in c24),
            "cust_small_txns_24h": sum(e[1] < SMALL_AMOUNT for e in c24),
            "new_device_for_cust": int(device not in links["customer_devices"].get(cust, none)),
            "new_merchant_for_cust": int(
                merchant not in links["customer_merchants"].get(cust, none)),
            "city_is_home": int(r["city"] == r["customer_home_city"]),
            "new_city_for_cust": int(r["city"] not in links["customer_cities"].get(cust, none)),
            "hour_familiarity": near / c.n if c.n else math.nan,
            "merchant_txns_1h": len(m.since(t - HOUR)),
            "merchant_txns_24h": len(m.since(t - DAY)),
            "amount_to_merchant_avg": amount / m.mean if m.n else math.nan,
            "device_txns_1h": sum(e[0] >= t - HOUR for e in d7),
            "device_txns_24h": sum(e[0] >= t - DAY for e in d7),
            "device_customers_ever": len(links["device_customers"].get(device, none)),
            "device_customers_7d": len({e[3][0] for e in d7}),
            "ip_customers_7d": len(
                {e[3] for e in windows["ip"].get(ip, empty).since(t - 7 * DAY)}),
            "email_customers_ever": len(links["email_customers"].get(r["email_id"], none)),
            "card_customers_ever": len(links["card_customers"].get(r["card_id"], none))
            if isinstance(r["card_id"], str) else 0,
            "cust_devices_ever": len(links["customer_devices"].get(cust, none)),
            "cust_devices_7d": len({e[3][0] for e in c7}),
            "cust_ips_7d": len({e[3][1] for e in c7}),
            "device_reports_known": reports["device"][device],
            "ip_reports_known": reports["ip"][ip],
            "merchant_reports_known": reports["merchant"][merchant],
            "merchant_report_rate": reports["merchant"][merchant] / (m.n + 50),
            "cust_reports_known": reports["customer"][cust],
            "neighbours_reported": sum(
                n != cust and reports["customer"][n] > 0 for n in neighbours),
            "component_customers": self.size.get(self._find(cust), 1),
            "new_ip_for_cust": new_ip,
            "new_email_for_cust": new_email,
            "new_card_for_cust": new_card,
            "new_category_for_cust": new_category,
            "new_method_for_cust": new_method,
            "novelty_count": sum(new),
            "cust_device_tenure_days": (t - device_first) / DAY if device_first else 0.0,
            "cust_ip_tenure_days": (t - ip_first) / DAY if ip_first else 0.0,
            "log_amount_zscore": c.log_zscore(amount),
            "amount_to_cust_max": amount / c.largest if c.n else math.nan,
            "amount_to_category_typical": amount / math.exp(cat.log_total / cat.n)
            if cat.n else math.nan,
            "is_round_amount": int(amount >= 100 and amount % 100 == 0),
            "cust_spend_24h_to_daily": (sum(e[1] for e in c24) + amount) / (c.total / cust_days)
            if c.n else math.nan,
            "cust_merchants_24h": len({e[3][2] for e in c24}),
            "merchant_surge_7d": len(m7) / (m.n / merchant_weeks) if m.n else math.nan,
            "merchant_customers_7d": len(merchant_customers),
            "merchant_new_customer_share_7d": _mean([e[3][1] for e in m7]),
            "merchant_amount_shift_7d": _mean([e[3][2] for e in m7]),
            "merchant_novelty_7d": _mean([e[3][3] for e in m7]),
            "cust_txns_at_merchant_7d": sum(e[3][2] == merchant for e in c7),
            "device_failed_24h": sum(e[2] for e in d7 if e[0] >= t - DAY),
            "device_cards_7d": len({e[3][1] for e in d7} - {None}),
            "device_new_customers_7d": sum(e[3][2] for e in d7),
            "card_txns_24h": len(windows["card"].get(card, empty).since(t - DAY)),
            "merchant_reports_30d": self._recent_reports("merchant", merchant, t),
            "device_reports_30d": self._recent_reports("device", device, t),
            "ip_reports_30d": self._recent_reports("ip", ip, t),
            "cust_reports_30d": self._recent_reports("customer", cust, t),
            "email_reports_known": reports["email"][r["email_id"]],
            "card_reports_known": reports["card"][card] if card else 0,
            "days_since_merchant_report": self._since_report("merchant", merchant, t),
            "days_since_cust_report": self._since_report("customer", cust, t),
            "merchant_reported_customers_7d": sum(
                reports["customer"][x] > 0 for x in merchant_customers if x != cust),
            "cust_reported_merchants_7d": sum(
                self._recent_reports("merchant", x, t) > 0 for x in cust_merchants),
        }

    def observe(self, r: dict) -> None:
        """Add a payment to history. It becomes visible once time moves past its timestamp."""
        self._advance(r["t"])
        self.pending.append(r)


def _mean(values: list) -> float:
    return sum(values) / len(values) if values else math.nan


def _seconds(series: pd.Series) -> np.ndarray:
    return series.astype("datetime64[us]").astype("int64").to_numpy() / 1e6


ENTITY_TIMES = ("customer_created_at", "account_opened_at", "device_first_seen_at",
                "merchant_onboarded_at")


def to_records(enriched: pd.DataFrame) -> Iterable[dict]:
    frame = enriched[INPUT_COLUMNS].copy()
    frame["t"] = _seconds(frame.pop("timestamp"))
    for column in ENTITY_TIMES:
        frame[column] = _seconds(frame[column])
    columns = {c: frame[c].tolist() for c in frame}
    for values in zip(*columns.values(), strict=True):
        yield dict(zip(columns, values, strict=True))


def build_features(tables: Tables) -> tuple[pd.DataFrame, FeatureState]:
    """Replay every payment. Returns features indexed by transaction id, and the final state."""
    state = FeatureState(tables.fraud_reports)
    rows, ids = [], []
    for record in to_records(enrich(tables)):
        rows.append(state.compute(record))
        ids.append(record["transaction_id"])
        state.observe(record)
    state.finish()
    return pd.DataFrame(rows, index=pd.Index(ids, name="transaction_id")), state


def as_matrix(features: pd.DataFrame, columns: list[str], categories: dict) -> pd.DataFrame:
    """Order columns and apply the training categories. Unseen values become missing."""
    out = features[columns].copy()
    for column in columns:
        if column in CATEGORICAL:
            out[column] = pd.Categorical(out[column], categories=categories[column])
        else:
            out[column] = out[column].astype(float)
    return out
