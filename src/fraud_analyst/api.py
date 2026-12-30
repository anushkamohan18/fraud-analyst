"""HTTP API and dashboard.

    uv run uvicorn fraud_analyst.api:app
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import AwareDatetime, BaseModel, Field, NaiveDatetime

from fraud_analyst.report import Report
from fraud_analyst.service import FraudService, NotFound

STATIC = Path(__file__).parent / "static"


class Payment(BaseModel):
    account_id: str
    device_id: str
    merchant_id: str
    ip_id: str
    email_id: str
    card_id: str | None = None
    amount_inr: float = Field(gt=0, le=1e8, allow_inf_nan=False)
    payment_method: Literal["UPI", "CARD", "NETBANKING", "WALLET"]
    city: str
    timestamp: NaiveDatetime | AwareDatetime | None = Field(
        None, description="Local time. Defaults to just after the last known payment.")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Decision(BaseModel):
    action: Literal["ALLOW", "ESCALATE", "BLOCK"]
    note: str = Field("", max_length=2000)


def create_app(service: FraudService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or FraudService()
        yield

    app = FastAPI(title="Fraud analyst", version="1.0", lifespan=lifespan)

    @app.exception_handler(NotFound)
    async def not_found(_: Request, exc: NotFound):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(_: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    def svc() -> FraudService:
        return app.state.service

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": svc().model.version,
                "transactions": len(svc().scored)}

    @app.post("/score_transaction")
    def score(payment: Payment):
        data = payment.model_dump(exclude_none=True)
        data.setdefault("card_id", None)
        if (ts := data.get("timestamp")) and ts.tzinfo:
            raise ValueError("timestamp must be local time without an offset")
        return svc().score_transaction(data)

    @app.get("/explain_transaction/{transaction_id}")
    def explain(transaction_id: str):
        return svc().explain_transaction(transaction_id)

    @app.get("/model_metrics")
    def model_metrics():
        return svc().performance()

    @app.get("/api/overview")
    def overview():
        return svc().overview()

    @app.get("/api/transactions")
    def transactions(limit: int = 50, offset: int = 0, search: str = "",
                     flagged_only: bool = True):
        return svc().queue(min(max(limit, 1), 200), max(offset, 0), search, flagged_only)

    @app.get("/api/transactions/{transaction_id}")
    def details(transaction_id: str):
        return svc().get_transaction_details(transaction_id)

    @app.get("/api/transactions/{transaction_id}/network")
    def network(transaction_id: str):
        return svc().network(transaction_id)

    @app.get("/api/transactions/{transaction_id}/similar_cases")
    def similar(transaction_id: str, k: int = 3):
        return svc().get_similar_cases(transaction_id, min(max(k, 1), 10))

    @app.post("/api/transactions/{transaction_id}/report")
    def report(transaction_id: str) -> Report:
        return svc().report(transaction_id)

    @app.post("/api/transactions/{transaction_id}/ask")
    def ask(transaction_id: str, body: Question) -> Report:
        return svc().report(transaction_id, body.question)

    @app.post("/api/transactions/{transaction_id}/decision")
    def decide(transaction_id: str, body: Decision):
        return svc().record_decision(transaction_id, body.action, body.note)

    @app.get("/api/banks")
    def banks():
        return svc().success_rate_by_bank()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
