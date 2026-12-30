"""Fraud campaigns. Each is a partial departure from the habits of the customer concerned.

Every campaign has a `camouflage` level: the chance that any one attribute simply follows the
customer's normal habit. Highly camouflaged campaigns are close to indistinguishable.
"""

from __future__ import annotations

from .config import DAY, FRAUD_MIX, FRAUD_MONTHS, HOUR, MIN, T_END
from .world import Customer, Device, World

CASH_LIKE = [
    "ELECTRONICS",
    "GIFT_CARDS",
    "WALLET_LOAD",
    "TRAVEL",
    "JEWELLERY",
    "DIGITAL_GOODS",
    "FASHION",
]
MONTH_STARTS = [0, 31, 62, 92, 123, 153, 184, 215, 243, 274, 304, 335, 365]


class FraudSimulator:
    def __init__(self, w: World, target: int):
        self.w = w
        self.rng = w.rng
        self.target = target
        self.campaign = 0
        self.plans: list[dict] = []
        self.small = target < 1000  # the sample uses smaller groups, so it has enough campaigns
        self.phase = {kind: self.rng.random() for kind in FRAUD_MIX}

    # ---- planning (before legitimate activity, so controlled accounts get a normal history) ----

    def plan(self) -> None:
        """Create the customers opened or bought for organised fraud. They look ordinary."""
        rng, w = self.rng, self.w
        for kind, size in (
            ("SHARED_DEVICE_RING", 22 if self.small else 38),
            ("MULE_ACCOUNT", 26 if self.small else 44),
        ):
            for _ in range(max(2, round(self.target * FRAUD_MIX[kind] / size))):
                start = self.start_time(kind)
                duration = int(rng.uniform(6, 28) * DAY)
                if kind == "SHARED_DEVICE_RING":
                    n = rng.randint(4, 6) if self.small else rng.randint(5, 11)
                else:
                    n = rng.randint(2, 4) if self.small else rng.randint(3, 7)
                city = w.pick_city()
                devices = [self.fraud_device(start) for _ in range(rng.randint(2, 4))]
                controlled = []
                for _ in range(round(n * rng.uniform(0.3, 0.7))):
                    created = start - int(rng.uniform(4, 200) * DAY)
                    end = min(T_END, start + duration + int(rng.uniform(0, 12) * DAY))
                    c = w.new_customer(created, end, city if rng.random() < 0.6 else None)
                    if kind == "SHARED_DEVICE_RING":
                        c.shared.append((rng.choice(devices), rng.choice(c.mobile_ips), 0.35))
                    controlled.append(c)
                self.plans.append(
                    {"kind": kind, "start": start, "duration": duration, "n": n, "city": city,
                         "devices": devices, "controlled": controlled}
                )  # fmt: skip

    def start_time(self, kind: str) -> int:
        """Spread campaigns evenly through the monthly intensity profile (golden-ratio steps)."""
        self.phase[kind] = (self.phase[kind] + 0.618034) % 1
        weights = FRAUD_MONTHS[kind]
        left = self.phase[kind] * sum(weights)
        for month, weight in enumerate(weights):
            if left < weight:
                break
            left -= weight
        first, last = MONTH_STARTS[month], MONTH_STARTS[month + 1]
        return int((first + left / weight * (last - first)) * DAY)

    def fraud_device(self, t: int) -> Device:
        """Attackers use both new devices and ones the platform has known for a long time."""
        aged = self.rng.random() < 0.55
        return self.w.new_device(t - int(self.rng.uniform(2, 500) * DAY) if aged else None)

    def fraud_ip(self, city: str) -> str:
        r = self.rng.random()
        if r < 0.25:
            return self.rng.choice(self.w.vpn_ips)
        if r < 0.75:
            return self.rng.choice(self.w.city_ips[city])
        return self.w.new_id("IP")

    def victims(self, n: int, t: int, city: str | None = None) -> list[Customer]:
        pool = [
            c for c in self.w.customers
            if c.created < t - 3 * DAY and c.end > t + DAY and (city is None or c.city == city)
        ]  # fmt: skip
        return self.rng.sample(pool, min(n, len(pool)))

    def attack_time(self, c: Customer, base: int, camouflage: float) -> int:
        """Same day as `base`; at the customer's usual hour, or whenever the attacker works."""
        if self.rng.random() < 0.45 + camouflage / 2:
            return base // DAY * DAY + self.w.habit_second_of_day(c)
        return base

    def run(self) -> None:
        for plan in self.plans:
            self.campaign += 1
            (self.ring if plan["kind"] == "SHARED_DEVICE_RING" else self.mules)(plan)
        for kind, method in (
            ("ACCOUNT_TAKEOVER", self.takeover),
            ("CARD_TESTING", self.card_testing),
            ("MERCHANT_COLLUSION", self.collusion),
        ):
            budget = self.target * FRAUD_MIX[kind]
            done = 0
            while done < budget * 0.93:
                self.campaign += 1
                before = len(self.w.payments)
                method(self.start_time(kind), budget - done)
                done += len(self.w.payments) - before

    # ---- typologies ----------------------------------------------------------------------

    def takeover(self, start: int, budget: float) -> None:
        """One actor takes over a few accounts. Later in the year the actor increasingly works
        through the victim's own device (remote access) instead of a new one."""
        rng, w = self.rng, self.w
        camouflage = rng.betavariate(1.6, 2.2)
        own_device = 0.15 + 0.5 * start / T_END
        n = rng.choice([1, 1, 1, 2, 2, 3, 4])
        ring = w.new_id("RNG") if n > 1 else None
        city = w.pick_city()
        device, ip = self.fraud_device(start), self.fraud_ip(city)
        t = start
        for c in self.victims(n, start):
            remote = rng.random() < own_device
            if not remote and rng.random() < 0.4:
                device, ip = self.fraud_device(t), self.fraud_ip(city)
            place = c.city if rng.random() < 0.45 + camouflage / 2 else city
            email = w.new_id("EML") if rng.random() < 0.12 else None
            when = self.attack_time(c, t, camouflage)
            for _ in range(rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 7])):
                mimic = rng.random() < camouflage
                w.pay(
                    c, when,
                    category=None if mimic else rng.choice(CASH_LIKE),
                    scale=1.0 if mimic else rng.uniform(0.8, 4.5),
                    device=None if remote else device,
                    ip=None if remote or rng.random() < camouflage * 0.5 else ip,
                    city=place, email=email, fail=0.12,
                    label=("ACCOUNT_TAKEOVER", ring, self.campaign),
                )  # fmt: skip
                when += int(rng.expovariate(1 / (rng.choice([0.2, 1, 8]) * HOUR))) + 30
            t += int(rng.uniform(0.1, 9) * DAY)

    def card_testing(self, start: int, budget: float) -> None:
        """Small payments on stolen cards, then a large one on some. Slower later in the year."""
        rng, w = self.rng, self.w
        late = start / T_END
        n = rng.randint(2, 6) if self.small else rng.randint(4, 12)
        city = w.pick_city()
        ring = w.new_id("RNG")
        devices = [self.fraud_device(start) for _ in range(rng.randint(1, 4))]
        merchants = [
            w.pick_merchant(rng.choice(["DIGITAL_GOODS", "CHARITY", "MOBILE_RECHARGE", "TRANSPORT", "FOOD_DINING"]),
                            city, start, online=True)
            for _ in range(rng.randint(2, 6))
        ]  # fmt: skip
        gap = rng.choice([4 * MIN, 20 * MIN, 2 * HOUR]) * (1 + 8 * late)
        for c in self.victims(n, start):
            t = start + int(rng.uniform(0, 3 + 6 * late) * DAY)
            device = rng.choice(devices)
            ip = self.fraud_ip(city)
            place = c.city if rng.random() < 0.5 else city
            if rng.random() < 0.25:  # malware on the victim's own phone
                device, ip, place = None, None, c.city
            common = {"device": device, "city": place, "method": "CARD",
                          "label": ("CARD_TESTING", ring, self.campaign)}  # fmt: skip
            t = self.attack_time(c, t, 0.0)
            for _ in range(rng.randint(2, 7)):
                m = rng.choice(merchants)
                amount = w.draw_amount(m.category, 1.0, t, rng.uniform(0.1, 1.0))
                if rng.random() < 0.3:
                    amount = float(rng.choice([1, 2, 5, 10, 20]))
                w.pay(c, t, merchant=m, amount=amount, ip=ip, fail=0.24, retry=False, **common)
                t += int(rng.expovariate(1 / gap)) + 15
            if rng.random() < 0.6:
                t += int(rng.expovariate(1 / (14 * HOUR))) + 5 * MIN
                for _ in range(rng.choice([1, 1, 2])):
                    w.pay(c, t, category=rng.choice(CASH_LIKE), scale=rng.uniform(1.2, 5),
                          ip=ip, fail=0.2, **common)  # fmt: skip
                    t += int(rng.expovariate(1 / (2 * HOUR))) + MIN

    def ring(self, plan: dict) -> None:
        """Accounts worked from a few devices for some weeks, then dropped. Later rings give most
        accounts their own device and are tied together by network or e-mail only."""
        rng, w = self.rng, self.w
        start, devices = plan["start"], plan["devices"]
        spread_out = rng.random() < 0.1 + 0.6 * start / T_END
        members = plan["controlled"] + self.victims(plan["n"] - len(plan["controlled"]), start)
        targets = [w.pick_merchant(rng.choice(CASH_LIKE), plan["city"], start) for _ in range(5)]
        ips = [self.fraud_ip(plan["city"]) for _ in range(rng.randint(2, 5))]
        emails = [w.new_id("EML") for _ in range(2)]
        ring_id = w.new_id("RNG")
        camouflage = rng.betavariate(1.8, 2.2)
        for c in members:
            own = self.fraud_device(start) if rng.random() < 0.5 else None
            email = rng.choice(emails) if rng.random() < (0.4 if spread_out else 0.12) else None
            for _ in range(rng.randint(2, 7)):
                t = start + int(rng.random() * plan["duration"])
                t = self.attack_time(c, t, camouflage)
                mimic = rng.random() < camouflage
                w.pay(
                    c, t,
                    merchant=rng.choice(targets) if rng.random() < 0.4 * (1 - camouflage) else None,
                    category=None if mimic else rng.choice(CASH_LIKE),
                    scale=1.0 if mimic else rng.uniform(0.7, 3.5),
                    device=own if spread_out else rng.choice(devices),
                    ip=rng.choice(ips) if rng.random() < 0.7 else None,
                    email=email, city=c.city, fail=0.09,
                    label=("SHARED_DEVICE_RING", ring_id, self.campaign),
                )  # fmt: skip

    def mules(self, plan: dict) -> None:
        """Accounts moving other people's money through resaleable goods, mostly on own devices."""
        rng, w = self.rng, self.w
        start = plan["start"]
        members = plan["controlled"] + self.victims(plan["n"] - len(plan["controlled"]), start)
        ring_id = w.new_id("RNG")
        handler_ip = self.fraud_ip(plan["city"])
        level = w.lognormal(4500, 0.6)
        for c in members:
            for _ in range(rng.randint(4, 13)):
                t = w.habit_time(c, start, min(T_END, start + plan["duration"]))
                if t is None:
                    continue
                handled = rng.random() < 0.22
                w.pay(
                    c, t,
                    category=rng.choice(CASH_LIKE) if rng.random() < 0.7 else None,
                    amount=w.round_amount(min(w.lognormal(level, 0.8), 95_000)),
                    device=plan["devices"][0] if handled else None,
                    ip=handler_ip if handled or rng.random() < 0.15 else None, fail=0.07,
                    label=("MULE_ACCOUNT", ring_id, self.campaign),
                )  # fmt: skip

    def collusion(self, start: int, budget: float) -> None:
        """A merchant records inflated or fictitious sales against a group of cooperating accounts."""
        rng, w = self.rng, self.w
        eligible = [
            m for m in w.merchants
            if m.onboarded < start - 10 * DAY
            and m.category in ("ELECTRONICS", "FASHION", "HOME_FURNISHING", "HEALTHCARE", "TRAVEL",
                               "JEWELLERY", "GROCERIES", "EDUCATION")
        ]  # fmt: skip
        m = rng.choice(eligible)
        ring_id = w.new_id("RNG")
        duration = int(rng.uniform(15, 55) * DAY)
        terminal = self.fraud_device(start)
        scale = rng.uniform(1.0, 3.2)
        size = rng.randint(5, 8) if self.small else rng.randint(8, 22)
        for c in self.victims(size, start, None if m.online else m.city):
            for _ in range(rng.randint(1, 5)):
                t = w.habit_time(c, start, min(T_END, start + duration))
                if t is None:
                    continue
                w.pay(
                    c, t, merchant=m, scale=scale, city=c.city,
                    device=terminal if rng.random() < 0.18 else None, fail=0.03,
                    label=("MERCHANT_COLLUSION", ring_id, self.campaign),
                )  # fmt: skip
