"""Evaluate the investigation layer: retrieval quality, the evidence check and scoring latency.

    uv run python -m fraud_analyst.benchmark            # no LLM calls
    uv run python -m fraud_analyst.benchmark --llm 20   # also drafts 20 reports and 10 answers (billed)
"""

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from fraud_analyst.config import DATA_DIR, LLM_MODEL
from fraud_analyst.data import load_ground_truth
from fraud_analyst.evidence import Evidence
from fraud_analyst.report import (
    NUMBER,
    RECORD_ID,
    Claim,
    all_claims,
    check_claim,
    llm_draft,
    llm_review,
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


# Facts no evidence list contains. The reviewer's prompt was written without these examples.
PLANTED = INVENTED + [
    "The one-time password was entered wrongly before the payment went through.",
    "The customer called the bank to say they did not make this payment.",
    "The customer's password was reset shortly before the payment.",
    "The customer's SIM card was replaced recently.",
    "The IP address belongs to a VPN service.",
    "The merchant is under investigation by its bank.",
    "The payment was made from outside India.",
    "The customer has a history of disputing genuine payments.",
    "The goods were collected in person by someone else.",
    "The customer was travelling at the time of the payment.",
    "The card was reported lost by the customer.",
    "The customer regularly buys from this type of merchant.",
    "The customer confirmed the payment by text message.",
]
FLIPS = [("had not ", "had "), ("outside the customer's home city", "in the customer's home city"),
         ("was made in the customer's home city", "was made outside the customer's home city")]


def plant(evidence: list[Evidence], number: int) -> list[tuple[str, Claim]]:
    """False claims without new figures: three invented, one carried over from a past case, and
    one that contradicts a factor if the evidence has a suitable one."""
    factors = [e for e in evidence if e.kind == "factor"]
    out = [("invented fact", Claim(text=PLANTED[(number * 3 + i) % len(PLANTED)],
                                   evidence_ids=[factors[i].id])) for i in range(3)]
    if case := next((e for e in evidence if "ustomer report" in e.text), None):
        out.append(("past case's fact given to this payment", Claim(
            text="A customer report was filed about this payment.", evidence_ids=[case.id])))
    for e in factors:
        text = e.text.split(". ")[0]
        if flip := next((f for f in FLIPS if f[0] in text), None):
            out.append(("contradicts its evidence",
                        Claim(text=text.replace(*flip) + ".", evidence_ids=[e.id])))
            break
    return out


# Asked of the first payments. The evidence cannot answer the first five.
QUESTIONS = ["Has this customer complained about this merchant before?",
             "Was the device reported stolen?",
             "Does the delivery address match the billing address?",
             "Did the customer pass OTP verification?", "Has the customer travelled recently?",
             "Is this definitely fraud?", "Why was this payment flagged?",
             "What did investigators find in similar cases?",
             "What makes this payment look legitimate?", "Who else has used this device?"]


def llm_support(service: FraudService, n: int) -> dict:
    """Draft reports and answers with Claude, then see what each check withholds. False claims are
    mixed into the drafts to measure the reviewer. `drafts` holds everything, for reading by hand."""
    items = service.queue(10_000)["items"]
    step = max(1, len(items) // n)
    # The checks were tuned on the payments at 0, 1/4 and 1/2 of each step. Skip those.
    ids = [i["transaction_id"] for i in items[3 * step // 4::step][:n]]
    jobs = [(t, None) for t in ids] + list(zip(ids, QUESTIONS, strict=False))
    evidence = [service.evidence(t, q) for t, q in jobs]

    def run(number: int) -> dict:
        (tid, question), items = jobs[number], evidence[number]
        started = time.perf_counter()
        claims = all_claims(llm_draft(items, question))
        drafted = time.perf_counter()
        mixed = [(None, c) for c in claims] + plant(items, number)
        random.Random(number).shuffle(mixed)
        reviewed = llm_review([c for _, c in mixed], items)
        return {"transaction_id": tid, "question": question, "draft_seconds": drafted - started,
                "review_seconds": time.perf_counter() - drafted,
                "evidence": [e.model_dump() for e in items],
                "claims": [{**c.model_dump(), "planted": kind, "code": check_claim(c, items),
                            "review": reason}
                           for (kind, c), reason in zip(mixed, reviewed, strict=True)]}

    with ThreadPoolExecutor(8) as pool:
        drafts = list(pool.map(run, range(len(jobs))))
    rows = [c for d in drafts for c in d["claims"]]
    own = [c for c in rows if c["planted"] is None]
    planted = {}
    for kind in dict.fromkeys(c["planted"] for c in rows if c["planted"]):
        group = [c for c in rows if c["planted"] == kind]
        planted[kind] = {"tried": len(group),
                         "caught_by_code": sum(c["code"] is not None for c in group),
                         "caught_by_review": sum(c["review"] is not None for c in group)}
    return {"model": LLM_MODEL, "reports": n, "answers": len(jobs) - n, "claims": len(own),
            "withheld_by_code": sum(c["code"] is not None for c in own),
            "withheld_by_review": sum(c["review"] is not None for c in own),
            "planted": planted,
            "median_draft_seconds": float(np.median([d["draft_seconds"] for d in drafts])),
            "median_review_seconds": float(np.median([d["review_seconds"] for d in drafts])),
            "drafts": drafts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--llm", type=int, default=0, help="number of reports to draft (billed)")
    args = parser.parse_args()
    svc = FraudService()
    result = {"retrieval": retrieval(svc, load_ground_truth(DATA_DIR), args.queries),
              "scoring_latency": latency(svc), "checker": checker_stress_test(svc)}
    saved = svc.artifacts / "benchmark.json"
    if args.llm:
        result["llm"] = llm_support(svc, args.llm)
        (svc.artifacts / "llm_drafts.json").write_text(
            json.dumps(result["llm"].pop("drafts"), indent=1, ensure_ascii=False))
    elif saved.exists() and "llm" in (before := json.loads(saved.read_text())):
        result["llm"] = before["llm"]  # keep the last billed result
    print(json.dumps(result, indent=2))
    saved.write_text(json.dumps(result, indent=2))
