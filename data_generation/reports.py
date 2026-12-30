"""What the business learns about fraud, and when."""

from __future__ import annotations

import math

from .config import (
    DAY,
    FALSE_REPORT_SHARE,
    LONG_TAIL,
    MAX_REPORT_DELAY,
    MIN,
    REPORT_DELAY,
    REPORT_PROB,
    REPORT_SOURCE_WEIGHTS,
    REPORT_SOURCES,
)  # fmt: skip
from .world import Payment


def delay(rng, source: str) -> int:
    median, sigma = REPORT_DELAY[source]
    days = median * math.exp(rng.gauss(0, sigma))
    if rng.random() < LONG_TAIL:
        days *= rng.uniform(2, 5)
    return max(10 * MIN, int(min(days, MAX_REPORT_DELAY - 7) * DAY))  # 7: weekly grouping


def make_reports(rng, payments: list[Payment]) -> dict[int, tuple[int, str, int]]:
    """Map payment position to (reported_at, source, group). One victim's payments in one week
    are normally reported together."""
    groups: dict[tuple, list[int]] = {}
    for i, p in enumerate(payments):
        if p.fraud_type:
            groups.setdefault((p.campaign, p.customer.id, p.t // (7 * DAY)), []).append(i)
    reports: dict[int, tuple[int, str, int]] = {}
    for g, members in enumerate(groups.values()):
        kind = payments[members[0]].fraud_type
        if rng.random() > REPORT_PROB[kind]:
            continue
        source = rng.choices(REPORT_SOURCES, REPORT_SOURCE_WEIGHTS[kind])[0]
        if source == "CHARGEBACK" and payments[members[0]].method != "CARD" and rng.random() < 0.6:
            source = "CUSTOMER_REPORT" if rng.random() < 0.6 else "BANK_ALERT"
        when = max(payments[i].t for i in members) + delay(rng, source)
        for i in members:
            failed = payments[i].failure is not None
            if failed and source == "CHARGEBACK":
                continue  # nothing was settled, so nothing can be charged back
            if rng.random() < (0.45 if failed else 0.9):
                reports[i] = (when + rng.randrange(0, 20 * MIN), source, g)
    # Friendly fraud and mistakes: mostly larger legitimate payments.
    wanted = max(3, round(len(reports) * FALSE_REPORT_SHARE / (1 - FALSE_REPORT_SHARE)))
    group = len(groups)
    while wanted:
        i = rng.randrange(len(payments))
        p = payments[i]
        if p.fraud_type or p.failure or i in reports or rng.random() > (p.amount + 200) / 6000:
            continue
        weights = [40, 45 if p.method == "CARD" else 8, 12, 3]
        source = rng.choices(REPORT_SOURCES, weights)[0]
        reports[i] = (p.t + delay(rng, source), source, group)
        group += 1
        wanted -= 1
    return reports
