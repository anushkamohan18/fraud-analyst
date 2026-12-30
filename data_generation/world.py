"""Entities and the habit-driven payment model shared by legitimate and fraudulent activity.

Fraud calls the same `pay` function as legitimate activity and overrides only what the attacker
changes. Everything else (rounding, seconds, failure reasons, ID format) has the same distribution,
so generator artefacts do not reveal the label.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from dataclasses import dataclass, field

from .config import (
    BANKS,
    BIG_TICKET,
    CATEGORIES,
    CITIES,
    DAY,
    FESTIVALS,
    HOUR,
    MIN,
    N_DAYS,
    PERIOD_START,
    PRICE_POINTS,
    SEGMENTS,
    T_END,
)  # fmt: skip

CITY_NAMES = list(CITIES)
CITY_WEIGHTS = [w for _, w in CITIES.values()]
CATEGORY_NAMES = list(CATEGORIES)


@dataclass
class Account:
    id: str
    kind: str
    bank: str
    opened: int
    cards: list[tuple[int, str]]  # (valid from, card token)

    def card_at(self, t: int) -> str:
        return [c for start, c in self.cards if start <= t][-1]


@dataclass
class Device:
    id: str
    kind: str
    os: str
    first_seen: int | None  # None: decided from first use


@dataclass
class Customer:
    id: str
    created: int
    end: int
    city: str
    segment: str
    spend: float
    rate: float
    peaks: tuple[float, float]
    spread: float
    methods: list[float]
    categories: list[float]
    home_ip: str
    mobile_ips: list[str]
    vpn: bool
    emails: list[str]
    accounts: list[Account] = field(default_factory=list)
    phones: list[tuple[int, Device]] = field(default_factory=list)  # (in use from, device)
    second: Device | None = None
    shared: list[tuple[Device, str, float]] = field(default_factory=list)  # device, ip, share
    favourites: list[Merchant] = field(default_factory=list)
    trips: list[tuple[int, int, str]] = field(default_factory=list)

    def city_at(self, t: int) -> str:
        for start, end, city in self.trips:
            if start <= t < end:
                return city
        return self.city

    def phone_at(self, t: int) -> Device:
        return [d for start, d in self.phones if start <= t][-1]


@dataclass
class Merchant:
    id: str
    category: str
    city: str
    onboarded: int
    online: bool


@dataclass
class Payment:
    t: int
    customer: Customer
    account: Account
    device: Device
    merchant: Merchant
    ip: str
    email: str
    card: str | None
    amount: float
    method: str
    city: str
    failure: str | None
    fraud_type: str | None = None
    ring: str | None = None
    campaign: int = -1


METHODS = ["UPI", "CARD", "NETBANKING", "WALLET"]
FAILURES = {
    "UPI": (["AUTH_FAILED", "INSUFFICIENT_FUNDS", "BANK_TIMEOUT", "LIMIT_EXCEEDED"], [30, 30, 30, 10]),
    "CARD": (["AUTH_FAILED", "INSUFFICIENT_FUNDS", "ISSUER_DECLINED", "BANK_TIMEOUT", "LIMIT_EXCEEDED"], [30, 22, 28, 12, 8]),
    "NETBANKING": (["AUTH_FAILED", "INSUFFICIENT_FUNDS", "BANK_TIMEOUT"], [35, 25, 40]),
    "WALLET": (["INSUFFICIENT_FUNDS", "BANK_TIMEOUT", "LIMIT_EXCEEDED"], [55, 30, 15]),
}  # fmt: skip


def day_profile() -> tuple[list[float], list[float]]:
    volume, basket = [], []
    start = PERIOD_START.toordinal()
    for d in range(N_DAYS):
        v, a = 1 + 0.12 * d / N_DAYS, 1.0  # slow adoption growth
        weekday = (start + d - 1) % 7
        if weekday >= 5:
            v *= 1.15
        for first, last, fv, fa in FESTIVALS:
            if first.toordinal() <= start + d <= last.toordinal():
                v, a = v * fv, fa
        volume.append(v)
        basket.append(a)
    return volume, basket


class World:
    def __init__(self, seed: int, n_customers: int, n_merchants: int):
        self.rng = random.Random(seed)
        self.used_ids: set[str] = set()
        self.volume, self.basket = day_profile()
        self.max_volume = max(self.volume)
        self.customers: list[Customer] = []
        self.payments: list[Payment] = []
        self.devices: list[Device] = []
        self.scale = n_customers
        self.city_ips = {
            c: [self.new_id("IP") for _ in range(max(25, int(n_customers * w / 100 * 0.7)))]
            for c, w in zip(CITY_NAMES, CITY_WEIGHTS)
        }
        self.vpn_ips = [self.new_id("IP") for _ in range(max(20, n_customers // 40))]
        self._make_merchants(n_merchants)

    # ---- helpers -------------------------------------------------------------------------

    def new_id(self, prefix: str) -> str:
        while True:
            token = f"{prefix}_{self.rng.getrandbits(48):012x}"
            if token not in self.used_ids:
                self.used_ids.add(token)
                return token

    def poisson(self, mean: float) -> int:
        limit, k, p = math.exp(-mean), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= limit:
                return k
            k += 1

    def lognormal(self, median: float, sigma: float) -> float:
        return median * math.exp(self.rng.gauss(0, sigma))

    def pick_city(self) -> str:
        return self.rng.choices(CITY_NAMES, CITY_WEIGHTS)[0]

    # ---- entities ------------------------------------------------------------------------

    def _make_merchants(self, n: int) -> None:
        rng = self.rng
        self.merchants: list[Merchant] = []
        weights = [CATEGORIES[c][0] ** 0.6 for c in CATEGORY_NAMES]

        def add(category: str, online: bool, onboarded: int) -> None:
            self.merchants.append(
                Merchant(self.new_id("MER"), category, self.pick_city(), onboarded, online)
            )

        for category in CATEGORY_NAMES:  # every category has an established online merchant
            for _ in range(3):
                add(category, True, -rng.randrange(400 * DAY, 2500 * DAY))
        for _ in range(n - len(self.merchants)):
            category = rng.choices(CATEGORY_NAMES, weights)[0]
            onboarded = (
                rng.randrange(0, T_END - 20 * DAY)
                if rng.random() < 0.2
                else -rng.randrange(DAY, 2500 * DAY)
            )
            add(category, rng.random() < CATEGORIES[category][3] * 0.45, onboarded)
        self.pools: dict[tuple[str, str | None], tuple[list[int], list[Merchant]]] = {}
        for m in sorted(self.merchants, key=lambda m: (m.onboarded, m.id)):
            key = (m.category, None if m.online else m.city)
            times, items = self.pools.setdefault(key, ([], []))
            times.append(m.onboarded)
            items.append(m)

    def new_device(self, first_seen: int | None, kind: str | None = None) -> Device:
        rng = self.rng
        kind = kind or rng.choices(["mobile", "desktop", "tablet"], [84, 13, 3])[0]
        os = {
            "mobile": (["Android", "iOS"], [86, 14]),
            "desktop": (["Windows", "macOS", "Linux"], [82, 13, 5]),
            "tablet": (["Android", "iPadOS"], [65, 35]),
        }[kind]
        device = Device(self.new_id("DEV"), kind, rng.choices(*os)[0], first_seen)
        self.devices.append(device)
        return device

    def new_customer(self, created: int | None = None, end: int | None = None,
                     city: str | None = None) -> Customer:  # fmt: skip
        """An ordinary customer. Accounts opened for fraud are drawn from the same model."""
        rng = self.rng
        if created is None:
            if rng.random() < 0.24:
                created = rng.randrange(0, T_END - 10 * DAY)
            else:
                created = -int(rng.random() ** 1.3 * 2300 * DAY) - rng.randrange(DAY)
        if end is None:
            end = T_END
            if rng.random() < 0.12:  # ordinary churn
                end = rng.randrange(max(created, 0) + 5 * DAY, T_END + 1)
        city = city or self.pick_city()
        segment = rng.choices(list(SEGMENTS), [s[0] for s in SEGMENTS.values()])[0]
        _, spend, rate, centre = SEGMENTS[segment]
        if rng.random() < 0.09:  # habitual late-night payers
            centre = 24.5
        centre = rng.gauss(centre, 1.6)
        methods = [
            0.66 * rng.gammavariate(4, 0.25),
            0.18 * rng.gammavariate(1.6, 0.62),
            0.055 * rng.gammavariate(1, 1),
            0.105 * rng.gammavariate(1, 1),
        ]
        c = Customer(
            id=self.new_id("CUS"), created=created, end=end, city=city, segment=segment,
            spend=spend * self.lognormal(1, 0.45), rate=rate * self.lognormal(1, 0.55),
            peaks=(centre, centre - rng.uniform(4, 8)), spread=rng.uniform(1.2, 2.8),
            methods=methods,
            categories=[CATEGORIES[k][0] * rng.gammavariate(1.5, 0.67) for k in CATEGORY_NAMES],
            home_ip=self.new_id("IP"), mobile_ips=rng.sample(self.city_ips[city], 6),
            vpn=rng.random() < 0.06,
            emails=[self.new_id("EML") for _ in range(1 + (rng.random() < 0.25))],
        )  # fmt: skip
        # Accounts: the first is a bank account opened with the profile, others follow later.
        kinds = ["CURRENT" if segment == "SMALL_BUSINESS" and rng.random() < 0.6 else "SAVINGS"]
        if rng.random() < (0.1 if segment == "STUDENT" else 0.38):
            kinds.append("CREDIT_CARD")
        if rng.random() < 0.15:
            kinds.append("SAVINGS")
        for i, kind in enumerate(kinds):
            opened = created
            if i:
                latest = max(created + DAY, min(end, T_END) - 5 * DAY)
                opened = rng.randrange(created, latest)
            cards = [(opened, self.new_id("CRD"))]
            if rng.random() < 0.1:  # replacement card
                cards.append((rng.randrange(max(opened, 0), T_END), self.new_id("CRD")))
            bank = rng.choices(list(BANKS), list(BANKS.values()))[0]
            c.accounts.append(Account(self.new_id("ACC"), kind, bank, opened, cards))
        # Phones: about a third of customers change phone during the year.
        known = None if created >= 0 else rng.randrange(created, 0)
        c.phones.append(
            (created, self.new_device(known, "mobile" if rng.random() < 0.95 else None))
        )
        if rng.random() < 0.34:
            start = rng.randrange(max(created, 0) + DAY, T_END)
            if rng.random() < 0.25:  # festival-season upgrade
                start = max(start % (25 * DAY) + 95 * DAY, max(created, 0) + DAY)
            c.phones.append((start, self.new_device(None, "mobile")))
        if rng.random() < 0.3:
            c.second = self.new_device(known, rng.choice(["desktop", "desktop", "tablet"]))
        for _ in range(
            self.poisson(2.2 if segment in ("SMALL_BUSINESS", "SELF_EMPLOYED") else 1.4)
        ):
            start = rng.randrange(0, T_END)
            c.trips.append((start, start + int(rng.uniform(1.5, 9) * DAY), self.pick_city()))
        for _ in range(rng.randint(7, 16)):
            c.favourites.append(self.pick_merchant(self.pick_category(c), city, max(created, 0)))
        self.customers.append(c)
        return c

    def add_shared_devices(self) -> None:
        """Hard negatives: families, assisted-payment shops and shared office or hostel networks."""
        rng = self.rng
        by_city: dict[str, list[Customer]] = {}
        for c in self.customers:
            by_city.setdefault(c.city, []).append(c)
        for members in by_city.values():
            pool = members[:]
            rng.shuffle(pool)
            cut = int(len(pool) * 0.22)
            family_pool, others = pool[:cut], pool[cut:]
            while len(family_pool) >= 2:
                family = [
                    family_pool.pop() for _ in range(min(len(family_pool), rng.randint(2, 4)))
                ]
                device = self.new_device(
                    -rng.randrange(DAY, 700 * DAY), rng.choice(["mobile", "tablet"])
                )
                for c in family:
                    c.home_ip = family[0].home_ip
                    c.shared.append((device, c.home_ip, rng.uniform(0.08, 0.5)))
            n_shops = int(len(members) / 60 + rng.random())
            for _ in range(n_shops):
                device = self.new_device(
                    -rng.randrange(DAY, 700 * DAY), rng.choice(["mobile", "desktop"])
                )
                ip = self.new_id("IP")
                for c in rng.sample(members, min(len(members), rng.randint(5, 25))):
                    c.shared.append((device, ip, rng.uniform(0.04, 0.35)))
            for _ in range(int(len(others) / 40 + rng.random())):
                ip = self.new_id("IP")
                for c in rng.sample(others, min(len(others), rng.randint(4, 18))):
                    c.mobile_ips[0] = ip

    # ---- habits --------------------------------------------------------------------------

    def pick_category(self, c: Customer) -> str:
        return self.rng.choices(CATEGORY_NAMES, c.categories)[0]

    def pick_merchant(
        self, category: str, city: str, t: int, online: bool | None = None
    ) -> Merchant:
        rng = self.rng
        if online is None:
            online = rng.random() < CATEGORIES[category][3]
        if not online and (category, city) in self.pools:
            times, items = self.pools[category, city]
            n = bisect_right(times, t)
            if n:
                return items[int(rng.random() ** 1.6 * n)]
        times, items = self.pools[category, None]
        return items[int(rng.random() ** 1.6 * bisect_right(times, t))]

    def draw_amount(self, category: str, spend: float, t: int, scale: float = 1.0) -> float:
        rng = self.rng
        _, median, sigma, _ = CATEGORIES[category]
        if category in PRICE_POINTS and scale < 2 and rng.random() < 0.7:
            return float(rng.choice(PRICE_POINTS[category]))
        day = min(max(t // DAY, 0), N_DAYS - 1)
        return self.round_amount(
            self.lognormal(median * spend**0.8 * self.basket[day] * scale, sigma)
        )

    def round_amount(self, x: float) -> float:
        """People and shops like round figures; fraud uses the same rounding."""
        r = self.rng.random()
        x = min(max(x, 1.0), 450_000.0)
        if r < 0.35 or x < 20:
            return round(x, 2) if x >= 20 else float(max(1, round(x)))
        if r < 0.62:
            return float(round(x))
        step = 10 if x < 1000 else 100 if x < 20000 else 500
        if r < 0.7 and x >= 100:
            return float(max(step, round(x / step) * step) - 1)
        return float(max(step, round(x / step) * step))

    def habit_second_of_day(self, c: Customer) -> int:
        rng = self.rng
        if rng.random() < 0.04:
            return rng.randrange(DAY)
        hour = rng.gauss(c.peaks[0] if rng.random() < 0.68 else c.peaks[1], c.spread)
        return int((hour % 24) * HOUR)

    def habit_time(self, c: Customer, start: int, end: int) -> int | None:
        """A payment time from the customer's active hours and the seasonal calendar."""
        rng = self.rng
        for _ in range(60):
            day = rng.randrange(start // DAY, max(start // DAY + 1, -(-end // DAY)))
            if not 0 <= day < N_DAYS or rng.random() * self.max_volume > self.volume[day]:
                continue
            t = day * DAY + self.habit_second_of_day(c)
            if start < t < end:
                return t
        return None

    def pay(self, c: Customer, t: int, *, category: str | None = None,
            merchant: Merchant | None = None, amount: float | None = None, scale: float = 1.0,
            device: Device | None = None, ip: str | None = None, email: str | None = None,
            city: str | None = None, method: str | None = None, fail: float = 0.045,
            label: tuple[str, str | None, int] | None = None, retry: bool = True) -> Payment | None:  # fmt: skip
        """Record one payment by habit, with optional overrides. May add a retry if it fails."""
        rng = self.rng
        if t >= T_END or t <= max(c.created, 0):
            return None
        city = city or c.city_at(t)
        if merchant is None:
            if category is None and city == c.city and rng.random() < 0.62:
                known = [m for m in c.favourites if m.onboarded < t]
                merchant = known[int(rng.random() ** 1.7 * len(known))] if known else None
            if merchant is None:
                merchant = self.pick_merchant(category or self.pick_category(c), city, t)
        if merchant.onboarded >= t:
            return None
        if not merchant.online:
            city = merchant.city
        if amount is None:
            amount = self.draw_amount(merchant.category, c.spend, t, scale)
        if method is None:
            w = c.methods[:]
            if amount > 20000:
                w = [w[0] * 0.5, w[1] * 2.5 + 0.1, w[2] * 3 + 0.05, w[3] * 0.1]
            if amount > 100_000:
                w[0] = w[3] = 0  # UPI and wallet limits
            method = rng.choices(METHODS, w)[0]
        open_accounts = [a for a in c.accounts if a.opened <= t]
        credit = [a for a in open_accounts if a.kind == "CREDIT_CARD"]
        bank = [a for a in open_accounts if a.kind != "CREDIT_CARD"]
        if method == "CARD" and credit and rng.random() < 0.7:
            account = credit[0]
        else:
            account = bank[0] if rng.random() < 0.8 else rng.choice(bank)
        if device is None:
            device = c.phone_at(t)
            r = rng.random()
            for shared, shared_ip, share in c.shared:
                if r < share and city == c.city:
                    device, ip = shared, ip or shared_ip
                    break
                r -= share
            else:
                if c.second and merchant.online and rng.random() < 0.35:
                    device = c.second
        if ip is None:
            r = rng.random()
            if c.vpn and r < 0.4:
                ip = rng.choice(self.vpn_ips)
            elif city == c.city:
                if r < 0.45:
                    ip = c.home_ip
                else:
                    ip = rng.choice(c.mobile_ips if r < 0.88 else self.city_ips[city])
            else:
                ip = rng.choice(self.city_ips[city])
        email = email or (c.emails[0] if rng.random() < 0.85 else rng.choice(c.emails))
        failed = rng.random() < fail * (1.8 if amount > 20000 else 1)
        payment = Payment(
            t, c, account, device, merchant, ip, email,
            account.card_at(t) if method == "CARD" else None, round(amount, 2), method, city,
            rng.choices(*FAILURES[method])[0] if failed else None, *(label or ()),
        )  # fmt: skip
        self.payments.append(payment)
        if failed and retry and rng.random() < 0.55:
            self.pay(
                c, t + rng.randrange(20, 15 * MIN), merchant=merchant, amount=amount,
                device=device, ip=ip, email=email, city=city, fail=0.15, label=label,
                method=method if rng.random() < 0.8 or amount > 100_000 else None,
            )  # fmt: skip
        return payment


def generate_legitimate(w: World) -> None:
    rng = w.rng
    for c in list(w.customers):
        start, end = max(c.created, 0), min(c.end, T_END)
        days = (end - start) / DAY
        for _ in range(w.poisson(c.rate * days / 30)):
            t = w.habit_time(c, start, end)
            if t is None:
                continue
            if rng.random() < 0.011:  # one-off large purchase
                w.pay(c, t, category=rng.choice(BIG_TICKET), scale=rng.uniform(2.5, 9))
            else:
                w.pay(c, t)
        # Legitimate bursts: outings, bill days, bulk orders and repeated small purchases.
        for _ in range(w.poisson((1.8 if c.segment == "SMALL_BUSINESS" else 0.55) * days / 365)):
            t = w.habit_time(c, start, end)
            if t is None:
                continue
            kind = rng.random()
            method = "CARD" if rng.random() < 0.35 else None
            merchant = w.pick_merchant(w.pick_category(c), c.city_at(t), t)
            small = rng.choice(["DIGITAL_GOODS", "TRANSPORT", "MOBILE_RECHARGE", "CHARITY"])
            for _ in range(rng.randint(3, 10)):
                if kind < 0.35:
                    w.pay(c, t, category=small, method=method, fail=0.12)
                elif kind < 0.6:
                    w.pay(c, t, merchant=merchant, method=method)
                else:
                    w.pay(c, t, method=method)
                t += int(rng.expovariate(1 / (9 * MIN))) + 15
        # Legitimate small trial payment followed by a large one to a new payee.
        for _ in range(w.poisson(0.45 * days / 365)):
            t = w.habit_time(c, start, end)
            if t is None:
                continue
            category = rng.choice(["RENT", "EDUCATION", "JEWELLERY", "TRAVEL", "ELECTRONICS"])
            merchant = w.pick_merchant(category, c.city_at(t), t)
            for _ in range(rng.randint(1, 2)):
                w.pay(c, t, merchant=merchant, amount=float(rng.choice([1, 1, 2, 5, 10, 50, 100])))
                t += rng.randrange(MIN, 40 * MIN)
            w.pay(c, t, merchant=merchant, scale=rng.uniform(1, 4))
