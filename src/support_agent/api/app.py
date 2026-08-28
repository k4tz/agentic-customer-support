from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from support_agent.bootstrap import get_settings, get_store, get_workflow
from support_agent.domain.models import FinalResult, TicketInput


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_settings().validate()
    await get_store().initialize()
    yield


app = FastAPI(title="Agentic Customer Support", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    settings = get_settings()
    return {"status": "ok", "orchestrator": "langgraph", "model_provider": settings.model_provider, "cache_backend": settings.cache_backend, "actions": "mock-only"}


@app.post("/tickets/investigate", response_model=FinalResult)
async def investigate(ticket: TicketInput) -> FinalResult:
    return await get_workflow().run(ticket)


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    result = await get_store().get_run(run_id)
    if not result:
        raise HTTPException(404, "Run not found")
    return result


@app.get("/runs/{run_id}/events")
async def get_events(run_id: str) -> list[dict]:
    if not await get_store().get_run(run_id):
        raise HTTPException(404, "Run not found")
    return await get_store().get_events(run_id)
