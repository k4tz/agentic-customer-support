from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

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
    return {"status": "ok", "orchestrator": "langgraph", "model_provider": settings.model_provider, "cache_backend": settings.cache_backend, "actions": "mock-only", "langsmith_tracing": settings.langsmith_tracing, "langsmith_project": settings.langsmith_project if settings.langsmith_tracing else None}


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _stream_investigation(ticket: TicketInput, request: Request) -> StreamingResponse:
    async def events():
        queue: asyncio.Queue[dict] = asyncio.Queue()

        async def publish(payload: dict) -> None:
            await queue.put(payload)

        task = asyncio.create_task(get_workflow().run(ticket, progress=publish))
        try:
            while not task.done() or not queue.empty():
                if await request.is_disconnected():
                    task.cancel()
                    return
                try:
                    progress = await asyncio.wait_for(queue.get(), timeout=0.25)
                    yield _sse("progress", progress)
                except TimeoutError:
                    continue
            result = await task
            yield _sse("result", result.model_dump(mode="json"))
        except asyncio.CancelledError:
            task.cancel()
            raise
        except Exception as exc:
            yield _sse("error", {"type": type(exc).__name__, "message": "The request could not be completed."})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post(
    "/tickets/investigate",
    response_model=FinalResult,
    responses={
        200: {
            "description": "A completed JSON result or an SSE progress stream, selected by the Accept header.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def investigate(ticket: TicketInput, request: Request) -> FinalResult | StreamingResponse:
    accepted_types = {part.split(";", 1)[0].strip().lower() for part in request.headers.get("accept", "").split(",")}
    if "text/event-stream" in accepted_types:
        return _stream_investigation(ticket, request)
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
