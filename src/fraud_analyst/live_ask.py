"""Server function that answers typed questions in the hosted demo. It keeps the API key secret.

`fraud_analyst.demo --live` copies this file to `api/ask.py`, where Vercel runs it. Visitors choose
a payment from the demo and send a question. They cannot supply evidence or instructions, and the
limits below apply to each running copy of the function. The API key's own limit is the hard cap.
"""

import json
import re
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from fraud_analyst.evidence import Evidence
from fraud_analyst.report import write_report

DATA = Path(__file__).resolve().parents[1] / "data" / "tx"
PER_VISITOR, PER_COPY, WINDOW = 5, 30, 60  # questions, questions, seconds
recent: dict[str, deque] = defaultdict(deque)


def allowed(visitor: str, now: float) -> bool:
    for key, limit in ((visitor, PER_VISITOR), ("everyone", PER_COPY)):
        while recent[key] and recent[key][0] < now - WINDOW:
            recent[key].popleft()
        if len(recent[key]) >= limit:
            return False
    recent[visitor].append(now)
    recent["everyone"].append(now)
    return True


def answer(body: bytes, visitor: str, client=None) -> tuple[int, dict]:
    try:
        sent = json.loads(body)
        tid, question = sent["transaction_id"], sent["question"].strip()
    except (ValueError, KeyError, TypeError, AttributeError):
        return 400, {"detail": "Send a transaction_id and a question."}
    if not isinstance(tid, str) or not re.fullmatch(r"TXN_[0-9a-f]{12}", tid):
        return 404, {"detail": "This payment is not in the demo."}
    if not 3 <= len(question) <= 300:
        return 400, {"detail": "Questions must be 3 to 300 characters long."}
    path = DATA / f"{tid}.json"
    if not path.exists():
        return 404, {"detail": "This payment is not in the demo."}
    if not allowed(visitor, time.monotonic()):
        return 429, {"detail": "Too many questions right now. Try again in a minute."}
    evidence = [Evidence(**e) for e in json.loads(path.read_text())["report"]["evidence"]]
    return 200, write_report(evidence, question, client).model_dump()


class handler(BaseHTTPRequestHandler):  # Vercel looks for this name
    def do_POST(self):
        size = int(self.headers.get("content-length") or 0)
        if size > 2000:
            status, reply = 413, {"detail": "That question is too long."}
        else:
            visitor = self.headers.get("x-real-ip") or self.client_address[0]
            status, reply = answer(self.rfile.read(size), visitor)
        data = json.dumps(reply, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
