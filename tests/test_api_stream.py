from __future__ import annotations

import importlib

from fastapi.testclient import TestClient

from tests.fakes import ScriptedModel
from tests.test_workflow import workflow


def test_sse_stream_emits_progress_and_final_result(monkeypatch, seeded_db, knowledge_index):
    api_module = importlib.import_module("support_agent.api.app")
    test_workflow = workflow(seeded_db, knowledge_index, ScriptedModel())
    monkeypatch.setattr(api_module, "get_workflow", lambda: test_workflow)

    with TestClient(api_module.app) as client:
        with client.stream(
            "POST",
            "/tickets/investigate",
            headers={"Accept": "text/event-stream"},
            json={"subject": "Hello", "message": "Hi there, what can you do?"},
        ) as response:
            body = "\n".join(response.iter_lines())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: progress" in body
    assert '"stage":"classifying"' in body
    assert '"stage":"responding"' in body
    assert "event: result" in body
    assert '"status":"acted"' in body


def test_investigation_returns_json_by_default(monkeypatch, seeded_db, knowledge_index):
    api_module = importlib.import_module("support_agent.api.app")
    test_workflow = workflow(seeded_db, knowledge_index, ScriptedModel())
    monkeypatch.setattr(api_module, "get_workflow", lambda: test_workflow)

    with TestClient(api_module.app) as client:
        response = client.post("/tickets/investigate", json={"subject": "Hello", "message": "Hi there, what can you do?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["status"] == "acted"
