FROM python:3.12-slim
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /uvx /bin/
COPY pyproject.toml uv.lock* README.md ./
COPY src ./src
COPY data ./data
COPY scripts ./scripts
RUN uv sync --frozen --no-dev
RUN uv run --no-sync python scripts/seed_knowledge.py
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "scripts/start_reference.py"]
