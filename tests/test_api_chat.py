from __future__ import annotations

import asyncio
import importlib
import threading

from fastapi.testclient import TestClient
from tests.fakes import ScriptedModel
from tests.test_workflow import workflow
from support_agent.adapters.sqlite import SQLiteStore


def terminal(ws):
    events = []
    while True:
        event = ws.receive_json()
        events.append(event)
        if event['event'] in {'result', 'error'}:
            return events


def test_chat_validation_history_and_session_customer(monkeypatch, seeded_db, knowledge_index):
    api = importlib.import_module('support_agent.api.app')
    real = workflow(seeded_db, knowledge_index, ScriptedModel())
    tickets = []

    class RecordingWorkflow:
        async def run(self, ticket, progress):
            tickets.append(ticket)
            return await real.run(ticket, progress=progress)

    monkeypatch.setattr(api, 'get_workflow', RecordingWorkflow)
    monkeypatch.setattr(api, 'get_store', lambda: SQLiteStore(seeded_db))
    with TestClient(api.app) as client:
        assert client.get('/').status_code == 200
        assert client.get('/static/chat.js').status_code == 200
        with client.websocket_connect('/ws/chat') as ws:
            ready = ws.receive_json()
            assert ready['event'] == 'ready'
            assert ready['data']['customer']['id'] == 'cus_demo'
            assert ready['data']['customer']['name'] == 'Manjeet Kumar'
            assert ready['data']['customer']['email'] == 'manjeet.kumar@example.test'
            for raw in ['not json', '{}', '{"message":"   "}', '{"message":"hi","history":[]}', '{"message":"hi","customer_id":"someone_else"}']:
                ws.send_text(raw)
                assert ws.receive_json()['event'] == 'error'
            for message in ('Hi there', 'Thanks'):
                ws.send_json({'message': message})
                events = terminal(ws)
                assert events[-1]['event'] == 'result'
                assert any(e['event'] == 'progress' for e in events)
            assert tickets[0].history == []
            assert tickets[0].customer_id == 'cus_demo'
            assert [t.role for t in tickets[1].history] == ['user', 'assistant']
            assert tickets[1].history[0].content == 'Hi there'
        with client.websocket_connect('/ws/chat') as ws:
            ws.receive_json()
            ws.send_json({'message': 'Hello'})
            terminal(ws)
            assert tickets[-1].history == []
            assert tickets[-1].customer_id == 'cus_demo'


def test_chat_busy_disconnect_cancels_work(monkeypatch, seeded_db):
    api = importlib.import_module('support_agent.api.app')
    cancelled = threading.Event()

    class WaitingWorkflow:
        async def run(self, ticket, progress):
            await progress({'stage': 'waiting'})
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    monkeypatch.setattr(api, 'get_workflow', WaitingWorkflow)
    monkeypatch.setattr(api, 'get_store', lambda: SQLiteStore(seeded_db))
    with TestClient(api.app) as client:
        with client.websocket_connect('/ws/chat') as ws:
            ws.receive_json()
            ws.send_json({'message': 'Hello'})
            assert ws.receive_json()['event'] == 'progress'
            ws.send_json({'message': 'Another'})
            assert ws.receive_json()['event'] == 'busy'
        assert cancelled.wait(2)


def test_chat_workflow_error_is_sanitized_and_recoverable(monkeypatch, seeded_db):
    api = importlib.import_module('support_agent.api.app')

    class BrokenWorkflow:
        async def run(self, ticket, progress):
            raise RuntimeError('private provider credentials')

    monkeypatch.setattr(api, 'get_workflow', BrokenWorkflow)
    monkeypatch.setattr(api, 'get_store', lambda: SQLiteStore(seeded_db))
    with TestClient(api.app) as client:
        with client.websocket_connect('/ws/chat') as ws:
            ws.receive_json()
            for _ in range(2):
                ws.send_json({'message': 'Hello'})
                event = ws.receive_json()
                assert event['event'] == 'error'
                assert 'private' not in str(event)
from pathlib import Path


def test_chat_ui_uses_authenticated_session_profile():
    root = Path('src/support_agent/api/static')
    html = (root / 'index.html').read_text(encoding='utf-8')
    javascript = (root / 'chat.js').read_text(encoding='utf-8')

    assert 'id="customer-profile"' in html
    assert "event.data.customer" in javascript
    assert "customer_id:" not in javascript
    assert 'id="identity-form"' not in html
    assert 'id="customer-id"' not in html
    assert 'Try duplicate charge' not in html
    assert 'API documentation' not in html
    assert "event.event === 'progress'" in javascript
    assert "setProgress(true)" in javascript
    assert "$('progress').textContent = event.data.message" not in javascript
