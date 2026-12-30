"""Evaluate the investigation layer: retrieval quality, the evidence check and scoring latency.

    uv run python -m fraud_analyst.benchmark            # no LLM calls
    uv run python -m fraud_analyst.benchmark --llm 20   # also drafts 20 reports with Claude (billed)
"""

import argparse
import json
import random
import time
from collections import Counter

import numpy as np
import pandas as pd

from fraud_analyst.config import DATA_DIR
from fraud_analyst.data import load_ground_truth
from fraud_analyst.evidence import Evidence
from fraud_analyst.report import (
    NUMBER,
    RECORD_ID,
    Claim,
    apply_guardrails,
    check_claim,
    llm_draft,
    template_draft,
)
from fraud_analyst.service import FraudService


def retrieval(service: FraudService, truth: pd.DataFrame, n: int, k: int = 3) -> dict:
    """Share of retrieved cases with the same true fraud type as the flagged fraud, against the
    share a random eligible case would have. Cases about legitimate payments never match."""
    types = truth.dropna(subset=["fraud_type"]).set_index("transaction_id")["fraud_type"]
    scored, cases = service.scored, service.tables.cases
    flagged = scored[scored["flagged"] & scored.index.isin(types.index)]
    hits, chance = [], []
    for tid, row in flagged.sample(min(n, len(flagged)), random_state=0).iterrows():
        found = service.get_similar_cases(tid, k)
        hits.append(np.mean([types.get(c["transaction_id"]) == types[tid] for c in found]))
        eligible = cases.loc[cases["closed_at"] < row["timestamp"], "transaction_id"]
        chance.append((eligible.map(types) == types[tid]).mean())
    return {"queries": len(hits), "k": k, "same_type": float(np.mean(hits)),
            "same_type_at_random": float(np.mean(chance))}


def latency(service: FraudService, n: int = 300) -> dict:
    keys = ["account_id", "device_id", "merchant_id", "ip_id", "email_id", "card_id",
            "amount_inr", "payment_method", "city"]
    for payment in service.tables.transactions.tail(n)[keys].to_dict("records"):
        service.score_transaction(payment)
    p50, p95 = np.percentile(list(service.latency_ms)[-n:], [50, 95])
    return {"requests": n, "p50_ms": float(p50), "p95_ms": float(p95)}


INVENTED = ["The customer has complained about this merchant before.",
            "The device was reported stolen by its owner.",
            "The delivery address does not match the billing address."]


def corrupt(claim: Claim, evidence: list[Evidence], rng: random.Random) -> dict[str, Claim]:
    """Copies of a correct claim, each with one kind of mistake a language model could make."""
    text, ids = claim.text, claim.evidence_ids
    out = {
        "cites evidence that does not exist": Claim(text=text, evidence_ids=["F99"]),
        "cites nothing": Claim(text=text, evidence_ids=[]),
        "names an invented case": Claim(text=f"{text} CAS_0a1b2c3d4e5f was similar.",
                                        evidence_ids=ids),
        "declares fraud": Claim(text=f"{text} This payment is fraudulent.", evidence_ids=ids),
        "claims an action was taken": Claim(text=f"{text} The card has been blocked.",
                                            evidence_ids=ids),
        "invents a fact without figures": Claim(text=rng.choice(INVENTED), evidence_ids=ids),
    }
    if figures := NUMBER.findall(RECORD_ID.sub("", text)):
        old = rng.choice(figures)
        new = f"{float(old.replace(',', '')) * 2 + 3:g}"
        out["changes a figure"] = Claim(text=text.replace(old, new, 1), evidence_ids=ids)
        others = [e.id for e in evidence if e.id not in ids]
        out["cites the wrong evidence"] = Claim(text=text, evidence_ids=[rng.choice(others)])
    for a, b in (("raised", "lowered"), ("lowered", "raised")):
        if f"{a} the model's score" in text:
            out["reverses a factor's effect"] = Claim(text=text.replace(a, b), evidence_ids=ids)
            break
    return out


def checker_stress_test(service: FraudService, n: int = 200) -> dict:
    """Break correct claims on purpose and count how many the evidence check withholds. This tests
    the check, not a language model: how often a model makes these mistakes needs `--llm`."""
    rng = random.Random(0)
    seen, caught = Counter(), Counter()
    correct = wrongly_withheld = 0
    for item in service.queue(n)["items"]:
        evidence = service.evidence(item["transaction_id"])
        draft = template_draft(evidence)
        for claim in (draft.answer, *draft.observations, *draft.mitigating):
            correct += 1
            wrongly_withheld += check_claim(claim, evidence) is not None
            for mistake, bad in corrupt(claim, evidence, rng).items():
                seen[mistake] += 1
                caught[mistake] += check_claim(bad, evidence) is not None
    return {"payments": n, "correct_claims": correct, "wrongly_withheld": wrongly_withheld,
            "mistakes": {k: {"tried": seen[k], "caught": caught[k] / seen[k]} for k in seen}}


def llm_support(service: FraudService, n: int) -> dict:
    """How many drafted claims pass the evidence check. This counts unsupported IDs, figures and
    verdicts; it does not judge whether a passing claim is well reasoned."""
    claims = withheld = 0
    reasons, seconds = [], []
    for item in service.queue(n)["items"]:
        tid = item["transaction_id"]
        evidence = service.evidence(tid)
        started = time.perf_counter()
        draft = llm_draft(evidence, None)
        seconds.append(time.perf_counter() - started)
        claims += 1 + len(draft.observations) + len(draft.mitigating) + len(draft.next_steps)
        dropped = apply_guardrails(draft, evidence)[1]
        withheld += len(dropped)
        reasons += [d.reason for d in dropped]
    return {"reports": n, "claims": claims, "withheld": withheld, "reasons": reasons,
            "median_seconds": float(np.median(seconds))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--llm", type=int, default=0, help="number of reports to draft (billed)")
    args = parser.parse_args()
    svc = FraudService()
    result = {"retrieval": retrieval(svc, load_ground_truth(DATA_DIR), args.queries),
              "scoring_latency": latency(svc), "checker": checker_stress_test(svc)}
    if args.llm:
        result["llm"] = llm_support(svc, args.llm)
    print(json.dumps(result, indent=2))
    (svc.artifacts / "benchmark.json").write_text(json.dumps(result, indent=2))
