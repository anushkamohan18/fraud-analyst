"""Export the dashboard as static files, so it can be hosted without a server.

    uv run python -m fraud_analyst.demo --out site

Holds the highest-priority flagged payments with their template reports. No model runs in the
browser, and decisions stay in the visitor's own browser.
"""

import argparse
import json
from pathlib import Path

from fraud_analyst.api import STATIC
from fraud_analyst.benchmark import latency
from fraud_analyst.report import Report, apply_guardrails, template_draft
from fraud_analyst.service import FraudService

BANNER = "Demo on synthetic data. Reports use the template, not the language model."


def template_report(service: FraudService, transaction_id: str) -> dict:
    evidence = service.evidence(transaction_id)
    draft, withheld = apply_guardrails(template_draft(evidence), evidence)
    return Report(**draft.model_dump(), source="template", withheld=withheld, evidence=evidence,
                  note="Written from a template. The full app can use Claude instead.").model_dump()


def export(service: FraudService, out: Path, payments: int = 300) -> None:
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
    for item in queue["items"]:
        tid = item["transaction_id"]
        write(f"tx/{tid}", {
            "details": {**service.get_transaction_details(tid), "decisions": []},
            "explain": service.explain_transaction(tid), "network": service.network(tid),
            "similar_cases": service.get_similar_cases(tid),
            "report": template_report(service, tid)})
    page = (STATIC / "index.html").read_text()
    page = page.replace("<script>", "<script>window.DEMO = true;</script>\n<script>", 1)
    page = page.replace("Synthetic data. A person makes every decision.", BANNER, 1)
    (out / "index.html").write_text(page)
    (out / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("site"))
    parser.add_argument("--payments", type=int, default=300)
    args = parser.parse_args()
    export(FraudService(), args.out, args.payments)
