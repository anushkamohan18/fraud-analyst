from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from fraud_analyst import spend
from fraud_analyst.evidence import Evidence
from fraud_analyst.report import (
    Claim,
    Draft,
    Review,
    Verdict,
    all_claims,
    check_claim,
    template_draft,
    write_report,
)

EVIDENCE = [
    Evidence(id="T1", kind="transaction", text="Transaction TXN1: ₹85,000 by UPI at 02:30"),
    Evidence(id="M1", kind="model", text="The model's fraud probability is 92.0%"),
    Evidence(id="F1", kind="factor",
             text="Customers seen on this device before: 8. This raised the model's score"),
    Evidence(id="F2", kind="factor",
             text="The merchant category is TRAVEL. This raised the model's score"),
    Evidence(id="C1", kind="case", text="Past case CASE-0001 (outcome CONFIRMED_FRAUD): shared"),
    Evidence(id="C2", kind="case", text="Past case CASE-0002 (outcome CLEARED): shared"),
]


def check(text, *ids):
    return check_claim(Claim(text=text, evidence_ids=list(ids)), EVIDENCE)


@pytest.mark.parametrize("text,ids", [
    ("The device had been used by 8 customers.", ["F1"]),
    ("The amount was ₹85000.", ["T1"]),
    ("Eight customers used the device, which raised the risk score.", ["F1"]),
    ("The probability is 92%.", ["M1"]),
    ("CASE-0001 was confirmed as fraud and also involved a shared device.", ["C1"]),
    ("As F1 shows, the device is shared.", ["F1"]),
    ("No, the evidence does not show that this is definitely fraud.", ["M1"]),
    ("Check whether the payment was fraudulent.", ["T1"]),
    ("Several factors raised the score, but there is no confirmed fraud.", ["F1"]),
    ("Two factors raised the score.", ["F1", "F2"]),
    ("One factor raised the score and one lowered the score.", ["F1", "F2"]),
    ("Both of the two past cases involved a shared device.", ["C1", "C2"]),
])
def test_supported_claims_pass(text, ids):
    assert check(text, *ids) is None


@pytest.mark.parametrize("text,ids,reason", [
    ("The device is shared.", [], "no evidence"),
    ("The device is shared.", ["F9"], "does not exist"),
    ("The device had 12 customers.", ["F1"], "figures"),
    ("The device had 8 customers.", ["T1"], "figures"),
    ("CASE-0777 looked the same.", ["C1"], "CASE-0777"),
    ("CAS_27b9cb6f62a8 looked the same.", ["C1"], "CAS_27b9cb6f62a8"),
    ("The device had twelve customers.", ["F1"], "figures"),
    ("The shared device lowered the model's score.", ["F1"], "otherwise"),
    ("This is clearly fraud.", ["F1"], "verdict"),
    ("The payment is fraudulent.", ["M1"], "verdict"),
    ("No, this is definitely fraud.", ["M1"], "verdict"),
    ("There is no doubt this payment is fraudulent.", ["T1"], "verdict"),
    ("The amount is not usual. This is clearly fraud.", ["T1"], "verdict"),
    ("The payment has been blocked.", ["T1"], "action"),
    ("Five factors raised the score.", ["F1", "F2"], "figures"),
    ("All three past cases involved a shared device.", ["C1", "C2"], "figures"),
])
def test_unsupported_claims_are_withheld(text, ids, reason):
    assert reason in check(text, *ids)


def test_template_passes_its_own_guardrails():
    draft = template_draft(EVIDENCE)
    for claim in [draft.answer, *draft.observations, *draft.mitigating, *draft.next_steps]:
        assert check_claim(claim, EVIDENCE) is None


def stub(draft, stop="end_turn", unsupported=(), skipped=(), review_stop="end_turn"):
    """A client that drafts `draft`, then reviews it and objects to the numbered claims."""
    def parse(output_format, **_):
        if output_format is Draft:
            return SimpleNamespace(stop_reason=stop, parsed_output=draft)
        verdicts = [Verdict(number=i, supported=i not in unsupported, problem="invented")
                    for i in range(1, len(all_claims(draft)) + 1) if i not in skipped]
        return SimpleNamespace(stop_reason=review_stop, parsed_output=Review(verdicts=verdicts))
    return SimpleNamespace(messages=SimpleNamespace(parse=parse))


def test_bad_llm_claims_never_reach_the_analyst():
    good = Claim(text="The device had been used by 8 customers.", evidence_ids=["F1"])
    bad = Claim(text="The device had 40 customers.", evidence_ids=["F1"])
    report = write_report(EVIDENCE, client=stub(
        Draft(answer=bad, observations=[good, bad], mitigating=[], next_steps=[])))
    assert report.source == "llm"
    assert report.observations == [good]
    assert len(report.withheld) == 2 and report.answer.evidence_ids == ["M1"]
    asked = write_report(EVIDENCE, "Why?", client=stub(
        Draft(answer=bad, observations=[], mitigating=[], next_steps=[])))
    assert "withheld" in asked.answer.text


def test_refusal_falls_back_to_template():
    report = write_report(EVIDENCE, "Why?", client=stub(None, "refusal"))
    assert report.source == "template" and "does not answer" in report.note


INVENTED = Claim(text="The device was reported stolen.", evidence_ids=["F1"])
SHARED = Claim(text="The device is shared.", evidence_ids=["F1"])
DRAFT = Draft(answer=SHARED, observations=[SHARED, INVENTED], mitigating=[], next_steps=[])


def test_review_withholds_invented_facts_that_code_cannot_catch():
    assert check_claim(INVENTED, EVIDENCE) is None
    report = write_report(EVIDENCE, client=stub(DRAFT, unsupported=[3]))
    assert report.observations == [SHARED] and report.note is None
    assert [w.text for w in report.withheld] == [INVENTED.text]


def test_claims_the_reviewer_skips_are_withheld():
    report = write_report(EVIDENCE, client=stub(DRAFT, skipped=[2]))
    assert [w.reason for w in report.withheld] == ["was not reviewed"]


def test_analyst_is_told_when_the_review_did_not_run():
    report = write_report(EVIDENCE, client=stub(DRAFT, review_stop="refusal"))
    assert report.source == "llm" and "did not run" in report.note


def test_spending_is_counted_and_stops_at_the_limit(monkeypatch):
    million = SimpleNamespace(input_tokens=1_000_000, output_tokens=1_000_000)
    spend.record("claude-haiku-5-5", million)
    spend.record("claude-haiku-5-5", million)
    assert spend.total() == pytest.approx(1.2)
    monkeypatch.setattr(spend, "BUDGET", 1.0)
    report = write_report(EVIDENCE, client=stub(DRAFT))
    assert report.source == "template" and "spending limit" in report.note


def test_spending_is_counted_correctly_from_many_threads():
    def use(_):
        spend.record("claude-haiku-5-5", SimpleNamespace(input_tokens=10_000, output_tokens=0))
        return spend.total()
    with ThreadPoolExecutor(16) as pool:
        assert min(pool.map(use, range(400))) > 0
    assert spend.total() == pytest.approx(0.4)
