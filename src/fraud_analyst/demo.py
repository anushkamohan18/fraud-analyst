"""Export the dashboard as static files, so it can be hosted without a server.

    uv run python -m fraud_analyst.demo                    # template reports
    uv run python -m fraud_analyst.demo --claude           # reports written now by Claude (billed)
    uv run python -m fraud_analyst.demo --claude --live    # also adds the question function

Holds the highest-priority flagged payments. Reports are written before publishing, so the API key
is never part of the site, and decisions stay in the visitor's own browser.
"""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fraud_analyst.api import STATIC
from fraud_analyst.benchmark import latency
from fraud_analyst.config import LLM_MODEL
from fraud_analyst.report import Report, apply_guardrails, template_draft, write_report
from fraud_analyst.service import FraudService

TEMPLATE_BANNER = "Demo on synthetic data. Reports use the template, not the language model."
CLAUDE_BANNER = f"Demo on synthetic data. Reports were written in advance by {LLM_MODEL}."
# Vercel does not promise that the site's root is importable, and only /tmp can be written to.
VERCEL_SETUP = """import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("FRAUD_SPEND_FILE", "/tmp/llm_spend.json")
os.environ.setdefault("FRAUD_LLM_BUDGET", "5")

"""
SERVER_FILES = ("__init__.py", "config.py", "evidence.py", "report.py", "spend.py")


def template_report(service: FraudService, transaction_id: str) -> dict:
    evidence = service.evidence(transaction_id)
    draft, withheld = apply_guardrails(template_draft(evidence), evidence)
    return Report(**draft.model_dump(), source="template", withheld=withheld, evidence=evidence,
                  note="Written from a template. The full app can use Claude instead.").model_dump()


def claude_reports(service: FraudService, ids: list[str]) -> dict[str, dict]:
    """Reports by Claude, kept on disk so that a rerun only pays for the missing ones."""
    saved = service.artifacts / f"demo_reports_{LLM_MODEL}.json"
    done = json.loads(saved.read_text()) if saved.exists() else {}
    todo = {tid: service.evidence(tid) for tid in ids if tid not in done}
    with ThreadPoolExecutor(12) as pool:
        reports = zip(todo, pool.map(write_report, todo.values()), strict=True)
        # A note means that Claude or its review was unavailable. Leave those for the next run.
        done |= {tid: r.model_dump() for tid, r in reports if r.note is None}
    saved.write_text(json.dumps(done, ensure_ascii=False))
    return done


def add_question_function(out: Path) -> None:
    """Everything Vercel needs to answer typed questions, except the API key."""
    package = Path(__file__).parent
    (out / "api").mkdir(exist_ok=True)
    (out / "fraud_analyst").mkdir(exist_ok=True)
    (out / "api" / "ask.py").write_text(VERCEL_SETUP + (package / "live_ask.py").read_text())
    for name in SERVER_FILES:
        shutil.copy(package / name, out / "fraud_analyst" / name)
    (out / "requirements.txt").write_text("anthropic>=2.25,<3\npydantic>=2,<3\n")
    (out / "vercel.json").write_text(json.dumps({"functions": {"api/ask.py": {
        "maxDuration": 60}}}, indent=2))


def export(service: FraudService, out: Path, payments: int = 300, claude: bool = False) -> None:
    (out / "data" / "tx").mkdir(parents=True, exist_ok=True)

    def write(name: str, value) -> None:
        (out / "data" / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")))

    latency(service)
    queue = service.queue(payments)
    write("queue", queue)
    write("overview", service.overview())
    write("banks", service.success_rate_by_bank())
    write("metrics", service.performance())
    written = claude_reports(service, [i["transaction_id"] for i in queue["items"]]) if claude else {}
    for item in queue["items"]:
        tid = item["transaction_id"]
        write(f"tx/{tid}", {
            "details": {**service.get_transaction_details(tid), "decisions": []},
            "explain": service.explain_transaction(tid), "network": service.network(tid),
            "similar_cases": service.get_similar_cases(tid),
            "report": written.get(tid) or template_report(service, tid)})
    page = (STATIC / "index.html").read_text()
    page = page.replace("<script>", "<script>window.DEMO = true;</script>\n<script>", 1)
    page = page.replace("Synthetic data. A person makes every decision.", CLAUDE_BANNER if claude else TEMPLATE_BANNER, 1)
    (out / "index.html").write_text(page)
    (out / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("site"))
    parser.add_argument("--payments", type=int, default=300)
    parser.add_argument("--claude", action="store_true", help="write reports with Claude (billed)")
    parser.add_argument("--live", action="store_true", help="add the question function for Vercel")
    args = parser.parse_args()
    export(FraudService(), args.out, args.payments, args.claude)
    if args.live:
        add_question_function(args.out)
