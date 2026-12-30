"""Turn a scored payment into numbered facts. Reports may only cite these."""

from datetime import datetime

from pydantic import BaseModel


class Evidence(BaseModel):
    id: str
    kind: str  # transaction | model | factor | case
    text: str


def _money(v):
    return f"₹{v:,.0f}"


def _duration(seconds):
    if seconds < 3600:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours" if seconds < 172800 else f"{seconds / 86400:.0f} days"


# Plain-language readings of each feature. Every one describes only what was known at the time.
FACTS = {
    "amount": lambda v: f"The payment amount is {_money(v)}",
    "hour": lambda v: f"The payment was made in the hour starting {int(v):02d}:00",
    "day_of_week": lambda v: "The payment was made on a " + (
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[int(v)],
    "is_night": lambda v: "The payment was made between midnight and 06:00" if v
    else "The payment was made outside the midnight to 06:00 window",
    "customer_age_days": lambda v: f"The customer had been registered for {v:.0f} days",
    "account_age_days": lambda v: f"The account had been open for {v:.0f} days",
    "device_age_days": lambda v: f"The device was first seen {v:.0f} days earlier",
    "merchant_age_days": lambda v: f"The merchant had been active for {v:.0f} days",
    "cust_txn_count": lambda v: f"The customer had {v:.0f} earlier payments",
    "cust_avg_amount": lambda v: f"The customer's average earlier payment was {_money(v)}",
    "amount_to_cust_avg": lambda v: f"The amount is {v:.1f} times the customer's earlier average",
    "amount_zscore": lambda v: f"The amount is {abs(v):.1f} standard deviations "
    f"{'above' if v >= 0 else 'below'} the customer's earlier average",
    "secs_since_last": lambda v: f"The customer's previous payment was {_duration(v)} earlier",
    "cust_txns_1h": lambda v: f"Customer payments in the preceding hour: {v:.0f}",
    "cust_txns_24h": lambda v: f"Customer payments in the preceding 24 hours: {v:.0f}",
    "cust_amount_24h": lambda v: f"Customer spend in the preceding 24 hours: {_money(v)}",
    "cust_failed_24h": lambda v: f"Customer failed payments in the preceding 24 hours: {v:.0f}",
    "cust_small_txns_24h": lambda v:
        f"Customer payments under ₹200 in the preceding 24 hours: {v:.0f}",
    "new_device_for_cust": lambda v: "The customer had not used this device before" if v
    else "The customer had used this device before",
    "new_merchant_for_cust": lambda v: "The customer had not paid this merchant before" if v
    else "The customer had paid this merchant before",
    "city_is_home": lambda v: "The payment was made in the customer's home city" if v
    else "The payment was made outside the customer's home city",
    "new_city_for_cust": lambda v: "The customer had not paid from this city before" if v
    else "The customer had paid from this city before",
    "hour_familiarity": lambda v:
        f"{v:.0%} of the customer's earlier payments were within two hours of this time of day",
    "merchant_txns_1h": lambda v: f"Merchant payments in the preceding hour: {v:.0f}",
    "merchant_txns_24h": lambda v: f"Merchant payments in the preceding 24 hours: {v:.0f}",
    "amount_to_merchant_avg": lambda v: f"The amount is {v:.1f} times the merchant's average",
    "device_txns_1h": lambda v: f"Payments from this device in the preceding hour: {v:.0f}",
    "device_txns_24h": lambda v: f"Payments from this device in the preceding 24 hours: {v:.0f}",
    "device_customers_ever": lambda v: f"Customers seen on this device before: {v:.0f}",
    "device_customers_7d": lambda v: f"Customers on this device in the preceding 7 days: {v:.0f}",
    "ip_customers_7d": lambda v: f"Customers on this IP in the preceding 7 days: {v:.0f}",
    "email_customers_ever": lambda v: f"Customers seen with this email before: {v:.0f}",
    "card_customers_ever": lambda v: f"Customers seen with this card before: {v:.0f}",
    "cust_devices_ever": lambda v: f"Devices the customer had used before: {v:.0f}",
    "cust_devices_7d": lambda v: f"Devices the customer used in the preceding 7 days: {v:.0f}",
    "cust_ips_7d": lambda v: f"IPs the customer used in the preceding 7 days: {v:.0f}",
    "device_reports_known": lambda v: f"Fraud reports already received for this device: {v:.0f}",
    "ip_reports_known": lambda v: f"Fraud reports already received for this IP: {v:.0f}",
    "merchant_reports_known": lambda v:
        f"Fraud reports already received for this merchant: {v:.0f}",
    "merchant_report_rate": lambda v:
        f"Smoothed fraud report rate for this merchant: {v:.2%} of payments",
    "cust_reports_known": lambda v: f"Fraud reports already received for this customer: {v:.0f}",
    "neighbours_reported": lambda v:
        f"Other customers sharing this device or IP with a known fraud report: {v:.0f}",
    "component_customers": lambda v:
        f"Customers linked to this one through shared devices, itself included: {v:.0f}",
    "new_ip_for_cust": lambda v: "The customer had not used this IP before" if v
    else "The customer had used this IP before",
    "new_email_for_cust": lambda v: "The customer had not used this email before" if v
    else "The customer had used this email before",
    "new_card_for_cust": lambda v: "The customer had not used this card before" if v
    else "No new card was involved",
    "new_category_for_cust": lambda v: "The customer had not paid this type of merchant before"
    if v else "The customer had paid this type of merchant before",
    "new_method_for_cust": lambda v: "The customer had not used this payment method before" if v
    else "The customer had used this payment method before",
    "novelty_count": lambda v: "Of the IP, email, device, merchant type, payment method and card, "
    f"the number new to this customer: {v:.0f}",
    "cust_device_tenure_days": lambda v:
        f"The customer had been using this device for {v:.0f} days",
    "cust_ip_tenure_days": lambda v: f"The customer had been using this IP for {v:.0f} days",
    "log_amount_zscore": lambda v: "The amount is "
    f"{'higher' if v >= 0 else 'lower'} than usual for the customer, scoring {abs(v):.1f} on a "
    "scale adjusted for skewed spending",
    "amount_to_cust_max": lambda v:
        f"The amount is {v:.1f} times the customer's largest earlier payment",
    "amount_to_category_typical": lambda v:
        f"The amount is {v:.1f} times the typical payment at this type of merchant",
    "is_round_amount": lambda v: "The amount is a round multiple of ₹100" if v
    else "The amount is not a round multiple of ₹100",
    "cust_spend_24h_to_daily": lambda v: "Customer spend over 24 hours, this payment included, is "
    f"{v:.1f} times their daily average",
    "cust_merchants_24h": lambda v:
        f"Merchants the customer paid in the preceding 24 hours: {v:.0f}",
    "merchant_surge_7d": lambda v:
        f"The merchant's payments in the preceding 7 days are {v:.1f} times its weekly average",
    "merchant_customers_7d": lambda v:
        f"Customers who paid this merchant in the preceding 7 days: {v:.0f}",
    "merchant_new_customer_share_7d": lambda v:
        f"First-time customers made {v:.0%} of this merchant's payments in the preceding 7 days",
    "merchant_amount_shift_7d": lambda v: "Payments to this merchant in the preceding 7 days were "
    f"{'above' if v >= 0 else 'below'} their customers' usual amounts, averaging {abs(v):.1f} on "
    "a scale adjusted for skewed spending",
    "merchant_novelty_7d": lambda v: "Payments to this merchant in the preceding 7 days used "
    f"{v:.1f} new details each on average, such as a new IP or card",
    "cust_txns_at_merchant_7d": lambda v:
        f"Customer payments to this merchant in the preceding 7 days: {v:.0f}",
    "device_failed_24h": lambda v:
        f"Failed payments from this device in the preceding 24 hours: {v:.0f}",
    "device_cards_7d": lambda v: f"Cards used on this device in the preceding 7 days: {v:.0f}",
    "device_new_customers_7d": lambda v:
        f"Customers who first used this device in the preceding 7 days: {v:.0f}",
    "card_txns_24h": lambda v: f"Payments with this card in the preceding 24 hours: {v:.0f}",
    "merchant_reports_30d": lambda v:
        f"Fraud reports received for this merchant in the preceding 30 days: {v:.0f}",
    "device_reports_30d": lambda v:
        f"Fraud reports received for this device in the preceding 30 days: {v:.0f}",
    "ip_reports_30d": lambda v:
        f"Fraud reports received for this IP in the preceding 30 days: {v:.0f}",
    "cust_reports_30d": lambda v:
        f"Fraud reports received for this customer in the preceding 30 days: {v:.0f}",
    "email_reports_known": lambda v: f"Fraud reports already received for this email: {v:.0f}",
    "card_reports_known": lambda v: f"Fraud reports already received for this card: {v:.0f}",
    "days_since_merchant_report": lambda v:
        f"The latest fraud report for this merchant arrived {v:.0f} days earlier",
    "days_since_cust_report": lambda v:
        f"The latest fraud report for this customer arrived {v:.0f} days earlier",
    "merchant_reported_customers_7d": lambda v: "Other customers with a known fraud report who "
    f"paid this merchant in the preceding 7 days: {v:.0f}",
    "cust_reported_merchants_7d": lambda v: "Merchants the customer paid in the preceding 7 days "
    f"that had a recent fraud report: {v:.0f}",
    "payment_method": lambda v: f"The payment method is {v}",
    "device_type": lambda v: f"The device type is {v}",
    "device_os": lambda v: f"The device operating system is {v}",
    "merchant_category": lambda v: f"The merchant category is {v}",
    "customer_segment": lambda v: f"The customer segment is {v}",
}


def describe(feature: str, value) -> str:
    if value is None and feature.startswith("days_since_"):
        return f"No fraud report was known for this {'merchant' if 'merchant' in feature else 'customer'}"
    if value is None:
        return f"No history was available for '{feature.replace('_', ' ')}'"
    return FACTS[feature](value) if feature in FACTS else f"{feature.replace('_', ' ')}: {value}"


def build_evidence(tx: dict, probability: float, flagged: bool, contributions: list[dict],
                   cases: list[dict], top: int = 8) -> list[Evidence]:
    when = datetime.fromisoformat(str(tx["timestamp"])).strftime("%Y-%m-%d %H:%M")
    status = "It was flagged for review" if flagged else "It was not flagged for review"
    out = [
        Evidence(id="T1", kind="transaction", text=(
            f"Transaction {tx['transaction_id']}: {_money(tx['amount_inr'])} by "
            f"{tx['payment_method']} to a {tx['merchant_category']} merchant from {tx['city']} "
            f"at {when}")),
        Evidence(id="M1", kind="model", text=(
            f"The model's fraud probability is {probability:.1%}. {status}")),
    ]
    for i, c in enumerate(contributions[:top], 1):
        direction = "raised" if c["shap"] > 0 else "lowered"
        out.append(Evidence(id=f"F{i}", kind="factor", text=(
            f"{describe(c['feature'], c['value'])}. This {direction} the model's score")))
    for i, c in enumerate(cases, 1):
        out.append(Evidence(id=f"C{i}", kind="case", text=(
            f"Past case {c['case_id']} (outcome {c['outcome']}): {c['summary']}")))
    return out
