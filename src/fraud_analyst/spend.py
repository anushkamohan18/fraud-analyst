"""A running total of what Claude calls have cost, and a limit that stops them.

The total is an estimate from token counts. The limit on the API key itself is the real cap.
"""

import fcntl
import json
import os
from pathlib import Path

from fraud_analyst.config import ARTIFACTS

FILE = Path(os.environ.get("FRAUD_SPEND_FILE", ARTIFACTS / "llm_spend.json"))
BUDGET = float(os.environ.get("FRAUD_LLM_BUDGET", "25"))  # dollars
# Dollars per million input and output tokens. An unlisted model is charged at the top rate.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-6": (2, 10),
          "claude-opus-5-6": (4, 20)}


class BudgetReached(RuntimeError):
    pass


def total() -> float:
    try:
        with FILE.open() as f:
            fcntl.flock(f, fcntl.LOCK_SH)  # wait for `record` to finish writing
            text = f.read()
        return json.loads(text)["usd"] if text else 0.0
    except FileNotFoundError:
        return 0.0


def check() -> None:
    if total() >= BUDGET:
        raise BudgetReached


def record(model: str, usage) -> None:
    into, out = PRICES.get(model, (10, 50))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with FILE.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        spent = json.loads(text)["usd"] if text else 0.0
        spent += (usage.input_tokens * into + usage.output_tokens * out) / 1e6
        f.truncate(0)
        f.write(json.dumps({"usd": spent}))
