"""The served model: LightGBM margin, calibrated probability and SHAP contributions."""

import math
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from fraud_analyst.config import Costs
from fraud_analyst.evaluate import expected_saving
from fraud_analyst.features import as_matrix


@dataclass(frozen=True)
class Rule:
    """Flag a payment that is likely enough to be fraud, or where a review should save enough."""

    min_probability: float
    min_saving: float


@dataclass
class FraudModel:
    booster: lgb.Booster
    columns: list[str]
    categories: dict
    calibration: tuple[float, float]  # slope and intercept applied to the raw margin
    rules: dict[str, Rule]
    rule: str  # the one in use
    costs: Costs
    version: str
    metadata: dict = field(default_factory=dict)

    def matrix(self, features: pd.DataFrame) -> pd.DataFrame:
        return as_matrix(features, self.columns, self.categories)

    # One thread: scoring is a row at a time, and on macOS LightGBM, scikit-learn and FAISS each
    # bundle OpenMP, which can crash when several start thread pools in one process.
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        margin = self.booster.predict(self.matrix(features), raw_score=True, num_threads=1)
        slope, intercept = self.calibration
        return 1 / (1 + np.exp(-(slope * margin + intercept)))

    def contributions(self, features: pd.DataFrame) -> np.ndarray:
        """SHAP values without the base value, one row per payment."""
        return self.booster.predict(
            self.matrix(features), pred_contrib=True, num_threads=1)[:, :-1]

    def explain(self, features: pd.DataFrame) -> list[dict]:
        """Exact TreeSHAP values in log-odds, before calibration. They are not percentages."""
        values = self.booster.predict(self.matrix(features), pred_contrib=True,
                                      num_threads=1)
        out = []
        for row, (_, raw) in zip(values, features[self.columns].iterrows(), strict=True):
            items = [
                {"feature": c, "value": clean(raw[c]), "shap": float(s)}
                for c, s in zip(self.columns, row[:-1], strict=True)
            ]
            items.sort(key=lambda i: -abs(i["shap"]))
            out.append({"base_value": float(row[-1]), "contributions": items})
        return out

    def saving(self, p, amount):
        return expected_saving(p, amount, self.costs)

    def flag(self, p, amount, rule: str | None = None):
        """Whether a person should review the payment."""
        r = self.rules[rule or self.rule]
        return (p >= r.min_probability) | (self.saving(p, amount) >= r.min_saving)

    def risk_level(self, p: float, amount: float) -> str:
        if not self.flag(p, amount):
            return "LOW"
        return "HIGH" if p >= 0.5 else "MEDIUM"


def clean(value):
    """JSON-safe scalar."""
    if value is None or value is pd.NaT or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value.item() if isinstance(value, np.generic) else value
