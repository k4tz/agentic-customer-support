from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from support_agent.bootstrap import get_settings, get_store, get_workflow
from support_agent.domain.models import ChatTurn, FinalResult, TicketInput


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_settings().validate()
    await get_store().initialize()
    yield


app = FastAPI(title="Agentic Customer Support", version="0.1.0", lifespan=lifespan)
static_path = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=static_path), name="static")


@app.get("/", include_in_schema=False)
async def chat_ui():
    return FileResponse(static_path / "index.html")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=10_000)
    subject: str = Field(default="Support chat", min_length=1, max_length=200)


@app.websocket("/ws/chat")
async def chat(websocket: WebSocket):
    await websocket.accept()
    history: list[ChatTurn] = []
    customer_id = get_settings().demo_customer_id
    task: asyncio.Task | None = None

    async def send(event: str, data: dict):
        await websocket.send_json({"event": event, "data": data})

    async def run_turn(message: ChatMessage):
        nonlocal history
        try:
            remaining = get_settings().max_ticket_characters - len(message.subject) - len(message.message)
            if remaining < 0:
                await send("error", {"message": "Message exceeds the configured ticket limit. Please shorten it."})
                return
            context = list(history)
            while context and sum(len(turn.content) for turn in context) > remaining:
                context = context[2:]
            ticket = TicketInput(subject=message.subject, message=message.message, customer_id=customer_id, history=context)

            async def publish(data: dict):
                await send("progress", data)

            result = await get_workflow().run(ticket, progress=publish)
            history = (context + [ChatTurn(role="user", content=message.message), ChatTurn(role="assistant", content=result.answer[:10_000])])[-12:]
            await send("result", result.model_dump(mode="json"))
        except (WebSocketDisconnect, OSError):
            return
        except Exception:
            logging.getLogger(__name__).exception("Chat investigation failed")
            await send("error", {"message": "The request could not be completed. Check the server logs and model connection, then try again."})

    try:
        profile = await get_store().get_customer_profile(customer_id)
        if profile is None:
            await send("error", {"message": "The demo customer is not seeded. Run scripts/seed_data.py and reconnect."})
            await websocket.close(code=1011)
            return
        await send("ready", {"message": "Connected", "customer": profile})
        while True:
            raw = await websocket.receive_text()
            if task is not None and not task.done():
                await send("busy", {"message": "Wait for the current reply before sending another message."})
                continue
            try:
                if len(raw) > 65_536:
                    raise ValueError("Message too large")
                message = ChatMessage.model_validate_json(raw)
            except (ValidationError, ValueError):
                await send("error", {"message": "Send a JSON object with a non-empty message (up to 10,000 characters) and an optional subject."})
                continue
            task = asyncio.create_task(run_turn(message))
    except WebSocketDisconnect:
        pass
    finally:
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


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
