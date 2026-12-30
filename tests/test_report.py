from types import SimpleNamespace

import pytest

from fraud_analyst.evidence import Evidence
from fraud_analyst.report import Claim, Draft, check_claim, template_draft, write_report

EVIDENCE = [
    Evidence(id="T1", kind="transaction", text="Transaction TXN1: ₹85,000 by UPI at 02:30"),
    Evidence(id="M1", kind="model", text="The model's fraud probability is 92.0%"),
    Evidence(id="F1", kind="factor",
             text="Customers seen on this device before: 8. This raised the model's score"),
    Evidence(id="C1", kind="case", text="Past case CASE-0001 (outcome CONFIRMED_FRAUD): shared"),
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
    ("The payment has been blocked.", ["T1"], "action"),
])
def test_unsupported_claims_are_withheld(text, ids, reason):
    assert reason in check(text, *ids)


def test_template_passes_its_own_guardrails():
    draft = template_draft(EVIDENCE)
    for claim in [draft.answer, *draft.observations, *draft.mitigating, *draft.next_steps]:
        assert check_claim(claim, EVIDENCE) is None


def stub(draft, stop="end_turn"):
    reply = SimpleNamespace(stop_reason=stop, parsed_output=draft)
    return SimpleNamespace(messages=SimpleNamespace(parse=lambda **_: reply))


def test_bad_llm_claims_never_reach_the_analyst():
    good = Claim(text="The device had been used by 8 customers.", evidence_ids=["F1"])
    bad = Claim(text="The device had 40 customers.", evidence_ids=["F1"])
    report = write_report(EVIDENCE, client=stub(
        Draft(answer=bad, observations=[good, bad], mitigating=[], next_steps=[])))
    assert report.source == "llm"
    assert report.observations == [good]
    assert len(report.withheld) == 2 and "withheld" in report.answer.text


def test_refusal_falls_back_to_template():
    report = write_report(EVIDENCE, "Why?", client=stub(None, "refusal"))
    assert report.source == "template" and "does not answer" in report.note
