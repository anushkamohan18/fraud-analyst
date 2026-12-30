"""Read-only MCP tools over the fraud service. Nothing here can block, edit or decide.

    uv run python -m fraud_analyst.mcp_server
"""

from functools import lru_cache

from mcp.server import MCPServer

from fraud_analyst.service import FraudService

mcp = MCPServer(
    "fraud-analyst",
    instructions="Read-only evidence about scored payments (synthetic data). A high probability "
    "is a reason to review, not proof of fraud. A human analyst makes every decision.",
)


@lru_cache(maxsize=1)
def service() -> FraudService:
    return FraudService()


@mcp.tool()
def list_flagged_transactions(limit: int = 10) -> dict:
    """List flagged payments, those where a review is expected to save the most first."""
    return service().queue(min(max(limit, 1), 50))


@mcp.tool()
def get_transaction_details(transaction_id: str) -> dict:
    """Get a payment's details, fraud probability and any analyst decisions."""
    return service().get_transaction_details(transaction_id)


@mcp.tool()
def explain_transaction(transaction_id: str) -> dict:
    """Get the ten features that moved a payment's score most, as SHAP values in log-odds."""
    result = service().explain_transaction(transaction_id)
    return {**result, "contributions": result["contributions"][:10]}


@mcp.tool()
def get_similar_cases(transaction_id: str, k: int = 3) -> list[dict]:
    """Find past investigations resembling a payment, closed before that payment was made."""
    return service().get_similar_cases(transaction_id, min(max(k, 1), 10))


@mcp.tool()
def score_transaction(account_id: str, device_id: str, merchant_id: str, ip_id: str, email_id: str,
                      amount_inr: float, payment_method: str, city: str,
                      card_id: str | None = None) -> dict:
    """Score a hypothetical new payment between known entities. Nothing is stored."""
    if amount_inr <= 0:
        raise ValueError("amount_inr must be positive")
    return service().score_transaction({
        "account_id": account_id, "device_id": device_id, "merchant_id": merchant_id,
        "ip_id": ip_id, "email_id": email_id, "amount_inr": amount_inr,
        "payment_method": payment_method, "city": city, "card_id": card_id})


@mcp.tool()
def success_rate_by_bank() -> list[dict]:
    """Payment success rate for each (fictional) issuing bank."""
    return service().success_rate_by_bank()


if __name__ == "__main__":
    mcp.run()
