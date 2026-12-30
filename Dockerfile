FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
ENV FRAUD_HOME=/app
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "fraud_analyst.api:app", "--host", "0.0.0.0", "--port", "8000"]
