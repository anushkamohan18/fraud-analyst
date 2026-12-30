import json
import subprocess
import sys

import pytest

from fraud_analyst import live_ask
from fraud_analyst.demo import add_question_function
from fraud_analyst.report import Claim, Draft
from tests.test_report import EVIDENCE, stub

TID = "TXN_0123456789ab"
CLAIM = Claim(text="The device is shared.", evidence_ids=["F1"])
CLIENT = stub(Draft(answer=CLAIM, observations=[], mitigating=[], next_steps=[]))


@pytest.fixture(autouse=True)
def demo_payment(tmp_path, monkeypatch):
    monkeypatch.setattr(live_ask, "DATA", tmp_path)
    live_ask.recent.clear()
    (tmp_path / f"{TID}.json").write_text(
        json.dumps({"report": {"evidence": [e.model_dump() for e in EVIDENCE]}}))


def ask(question="Why was it flagged?", tid=TID, visitor="a"):
    body = json.dumps({"transaction_id": tid, "question": question}).encode()
    return live_ask.answer(body, visitor, CLIENT)


def test_answers_a_question_about_a_demo_payment():
    status, reply = ask()
    assert status == 200 and reply["source"] == "llm" and reply["answer"]["text"] == CLAIM.text


@pytest.mark.parametrize("sent,status", [
    ({"tid": "../../etc/passwd"}, 404), ({"tid": "TXN_ffffffffffff"}, 404), ({"tid": 5}, 404),
    ({"question": "x" * 301}, 400), ({"question": " "}, 400), ({"question": 5}, 400),
])
def test_rejects_anything_else(sent, status):
    assert ask(**sent)[0] == status


def test_rejects_malformed_requests():
    assert live_ask.answer(b"not json", "a")[0] == live_ask.answer(b"[]", "a")[0] == 400


def test_limits_each_visitor_and_everyone_together():
    assert [ask()[0] for _ in range(6)] == [200] * 5 + [429]
    assert ask(visitor="b")[0] == 200
    assert [ask(visitor=str(i))[0] for i in range(30)].count(200) == 24


def test_live_site_has_what_the_function_imports_and_no_key(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    add_question_function(tmp_path)
    code = "import runpy; runpy.run_path('api/ask.py')"
    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, check=True)
    assert not any("sk-ant" in f.read_text() for f in tmp_path.rglob("*.*") if f.suffix != ".pyc")
