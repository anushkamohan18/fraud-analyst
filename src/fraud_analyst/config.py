"""Paths and business assumptions. Every rupee figure here is an assumption, not a measurement."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("FRAUD_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("FRAUD_DATA", ROOT / "data" / "full"))
ARTIFACTS = Path(os.environ.get("FRAUD_ARTIFACTS", ROOT / "artifacts"))
MODEL_VERSION = "3.0"
LLM_MODEL = os.environ.get("FRAUD_LLM_MODEL", "claude-haiku-5-5")


@dataclass(frozen=True)
class Costs:
    review: float = 60.0  # analyst time per flagged payment
    friction: float = 150.0  # goodwill and lost sales per legitimate payment flagged
    loss_rate: float = 1.0  # share of the amount lost when fraud is missed


@dataclass(frozen=True)
class Split:
    """Fractions of the timeline. Validation rolls forward through `folds` equal blocks between
    `cv_start` and `test_start`: each block is scored by a model that saw only earlier payments."""

    warmup: float = 0.04
    cv_start: float = 0.50
    test_start: float = 0.835
    folds: int = 4


COSTS = Costs()
SPLIT = Split()
REVIEW_CAPACITY_PER_DAY = 25  # sets the "balanced" cutoff
# Which flagging rule fills the review queue: "savings", "balanced" or "precise".
# See `flagging_rules` in train.py.
FLAGGING_RULE = os.environ.get("FRAUD_RULE", "balanced")
