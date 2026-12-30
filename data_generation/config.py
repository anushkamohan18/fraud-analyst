"""Constants and assumptions. Times are integer seconds since PERIOD_START (naive IST)."""

from __future__ import annotations

from datetime import date, datetime

PERIOD_START = datetime(2025, 7, 1)
N_DAYS = 365
MIN = 60
HOUR = 3600
DAY = 86400
T_END = N_DAYS * DAY

# customers = ordinary customers; fraud = target number of fraudulent attempts
SIZES = {
    "sample": {"customers": 440, "merchants": 420, "fraud": 420},
    "full": {"customers": 5600, "merchants": 2200, "fraud": 5500},
}

# Fictional institutions.
BANKS = {
    "Aranya Trust Bank": 22, "Deccan Crest Bank": 18, "Meghdoot Bank": 15,
    "Nakshatra Commercial Bank": 13, "Sagarika Peoples Bank": 11, "Vindhya Crown Bank": 9,
    "Udaan Digital Bank": 7, "Tamra Mercantile Bank": 5,
}  # fmt: skip

# city: (state, weight)
CITIES = {
    "Mumbai": ("Maharashtra", 14), "Delhi": ("Delhi", 13), "Bengaluru": ("Karnataka", 12),
    "Hyderabad": ("Telangana", 9), "Chennai": ("Tamil Nadu", 8), "Kolkata": ("West Bengal", 7),
    "Pune": ("Maharashtra", 7), "Ahmedabad": ("Gujarat", 6), "Jaipur": ("Rajasthan", 4),
    "Lucknow": ("Uttar Pradesh", 4), "Surat": ("Gujarat", 3), "Kochi": ("Kerala", 3),
    "Indore": ("Madhya Pradesh", 3), "Nagpur": ("Maharashtra", 2), "Patna": ("Bihar", 2),
    "Bhopal": ("Madhya Pradesh", 2), "Chandigarh": ("Chandigarh", 2),
    "Coimbatore": ("Tamil Nadu", 2), "Visakhapatnam": ("Andhra Pradesh", 2),
    "Guwahati": ("Assam", 1.5), "Bhubaneswar": ("Odisha", 1.5), "Ranchi": ("Jharkhand", 1.2),
    "Dehradun": ("Uttarakhand", 1), "Panaji": ("Goa", 0.8),
}  # fmt: skip

# category: (frequency weight, median INR, log-sigma, probability of being online)
CATEGORIES = {
    "GROCERIES": (20, 420, 0.8, 0.30), "FOOD_DINING": (17, 260, 0.7, 0.45),
    "TRANSPORT": (12, 130, 0.7, 0.55), "FUEL": (6, 550, 0.6, 0.0),
    "UTILITIES": (6, 950, 0.7, 1.0), "MOBILE_RECHARGE": (6, 299, 0.4, 1.0),
    "FASHION": (6, 1300, 0.8, 0.55), "ELECTRONICS": (2.5, 5200, 1.1, 0.6),
    "TRAVEL": (3, 3200, 0.9, 0.85), "HEALTHCARE": (5, 650, 0.9, 0.2),
    "EDUCATION": (1.5, 4500, 0.9, 0.6), "ENTERTAINMENT": (4, 350, 0.6, 0.7),
    "DIGITAL_GOODS": (4, 199, 0.8, 1.0), "JEWELLERY": (0.7, 14000, 0.9, 0.15),
    "WALLET_LOAD": (2.5, 1000, 0.9, 1.0), "GIFT_CARDS": (1.2, 1000, 0.8, 1.0),
    "HOME_FURNISHING": (1.5, 2400, 0.9, 0.5), "INSURANCE": (0.8, 5200, 0.7, 1.0),
    "RENT": (1.2, 13000, 0.5, 1.0), "CHARITY": (0.8, 400, 0.9, 0.8),
}  # fmt: skip
PRICE_POINTS = {
    "MOBILE_RECHARGE": [149, 199, 239, 299, 299, 349, 399, 479, 666, 719, 859],
    "DIGITAL_GOODS": [29, 49, 59, 99, 119, 149, 199, 199, 299, 399, 499, 799, 1499],
    "ENTERTAINMENT": [99, 149, 180, 199, 250, 299, 320, 499, 649],
    "GIFT_CARDS": [100, 250, 500, 500, 1000, 1000, 2000, 3000, 5000],
    "WALLET_LOAD": [100, 200, 500, 500, 1000, 2000, 3000, 5000],
    "CHARITY": [11, 21, 51, 101, 251, 501, 501, 1001, 2100, 5100],
}
BIG_TICKET = ["ELECTRONICS", "JEWELLERY", "TRAVEL", "EDUCATION", "HOME_FURNISHING", "HEALTHCARE"]

# segment: (weight, spend multiplier, payments per 30 days, typical centre hour)
SEGMENTS = {
    "SALARIED": (40, 1.15, 5.4, 17.5), "STUDENT": (17, 0.55, 5.8, 19.5),
    "SELF_EMPLOYED": (15, 1.3, 5.6, 15.5), "SMALL_BUSINESS": (8, 2.4, 7.5, 14.0),
    "HOMEMAKER": (12, 0.85, 4.4, 13.5), "RETIRED": (8, 0.9, 3.2, 11.5),
}  # fmt: skip

# Relative payment volume and basket size around festivals: (first day, last day, volume, amount)
FESTIVALS = [
    (date(2025, 8, 8), date(2025, 8, 16), 1.2, 1.1),  # Raksha Bandhan, Independence Day sales
    (date(2025, 9, 22), date(2025, 10, 2), 1.35, 1.15),  # Navratri to Dussehra
    (date(2025, 10, 11), date(2025, 10, 21), 1.8, 1.35),  # Dhanteras and Diwali
    (date(2025, 12, 22), date(2026, 1, 1), 1.3, 1.15),
    (date(2026, 3, 1), date(2026, 3, 5), 1.25, 1.1),  # Holi
    (date(2026, 3, 17), date(2026, 3, 21), 1.2, 1.15),  # Eid al-Fitr
]

# Share of fraudulent attempts, and relative intensity by month (Jul ... Jun). These create drift.
FRAUD_MIX = {
    "ACCOUNT_TAKEOVER": 0.31, "SHARED_DEVICE_RING": 0.21, "CARD_TESTING": 0.19,
    "MULE_ACCOUNT": 0.16, "MERCHANT_COLLUSION": 0.13,
}  # fmt: skip
FRAUD_MONTHS = {
    "ACCOUNT_TAKEOVER": [1, 1, 1, 1.6, 1, 1.1, 1, 1, 1, 1, 1, 1],
    "SHARED_DEVICE_RING": [1.2, 1.2, 1, 1.5, 1.2, 1, 0.8, 0.8, 1, 1, 0.9, 0.8],
    "CARD_TESTING": [2.5, 2.5, 2.2, 2.2, 1.6, 1.3, 1, 0.8, 0.7, 0.6, 0.5, 0.5],
    "MULE_ACCOUNT": [0.3, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.5, 1.9, 2.2, 2.4],
    "MERCHANT_COLLUSION": [0, 0, 0, 0, 0, 0, 0.6, 1, 1.4, 1.8, 2, 2],
}

# Probability that one victim's or account's fraud is ever reported, and who reports it.
REPORT_PROB = {
    "ACCOUNT_TAKEOVER": 0.88, "SHARED_DEVICE_RING": 0.72, "CARD_TESTING": 0.78,
    "MULE_ACCOUNT": 0.58, "MERCHANT_COLLUSION": 0.5,
}  # fmt: skip
REPORT_SOURCES = ["CUSTOMER_REPORT", "CHARGEBACK", "BANK_ALERT", "ANALYST_REVIEW"]
REPORT_SOURCE_WEIGHTS = {
    "ACCOUNT_TAKEOVER": [55, 22, 18, 5], "SHARED_DEVICE_RING": [12, 35, 25, 28],
    "CARD_TESTING": [25, 38, 27, 10], "MULE_ACCOUNT": [15, 12, 40, 33],
    "MERCHANT_COLLUSION": [15, 42, 10, 33],
}  # fmt: skip
# source: (median delay in days, log-sigma)
REPORT_DELAY = {
    "CUSTOMER_REPORT": (2.2, 1.0), "BANK_ALERT": (0.6, 1.0),
    "ANALYST_REVIEW": (9.0, 0.8), "CHARGEBACK": (30.0, 0.5),
}  # fmt: skip
MAX_REPORT_DELAY = 180  # days
LONG_TAIL = 0.05  # share of reports delayed a further 2 to 5 times
FALSE_REPORT_SHARE = 0.05
