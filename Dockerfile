FROM python:3.12-slim
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /uvx /bin/
COPY pyproject.toml uv.lock* README.md ./
COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "support_agent.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

