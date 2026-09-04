from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from pathlib import Path

from support_agent.domain.models import ActionResult, AuditEvent, EvidenceItem, FinalResult, ProposedAction


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS customers(id TEXT PRIMARY KEY,name TEXT NOT NULL,email TEXT NOT NULL,status TEXT NOT NULL,created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS subscriptions(id TEXT PRIMARY KEY,customer_id TEXT NOT NULL,plan TEXT,status TEXT,started_at TEXT,renewal_at TEXT,cancelled_at TEXT,FOREIGN KEY(customer_id) REFERENCES customers(id));
CREATE TABLE IF NOT EXISTS transactions(id TEXT PRIMARY KEY,customer_id TEXT NOT NULL,subscription_id TEXT,amount_minor INTEGER NOT NULL,currency TEXT NOT NULL,type TEXT NOT NULL,status TEXT NOT NULL,occurred_at TEXT NOT NULL,external_ref TEXT,FOREIGN KEY(customer_id) REFERENCES customers(id));
CREATE INDEX IF NOT EXISTS idx_transactions_customer_time ON transactions(customer_id,occurred_at);
CREATE TABLE IF NOT EXISTS refunds(id TEXT PRIMARY KEY,transaction_id TEXT NOT NULL,customer_id TEXT NOT NULL,amount_minor INTEGER NOT NULL,status TEXT NOT NULL,reason TEXT,created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets(id TEXT PRIMARY KEY,customer_id TEXT,category TEXT NOT NULL,summary TEXT NOT NULL,status TEXT NOT NULL,created_at TEXT NOT NULL,resolved_at TEXT);
CREATE INDEX IF NOT EXISTS idx_tickets_customer_time ON tickets(customer_id,created_at);
CREATE TABLE IF NOT EXISTS mock_actions(id TEXT PRIMARY KEY,run_id TEXT NOT NULL,type TEXT NOT NULL,payload_json TEXT NOT NULL,idempotency_key TEXT UNIQUE NOT NULL,status TEXT NOT NULL,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS workflow_runs(run_id TEXT PRIMARY KEY,ticket_id TEXT NOT NULL,status TEXT NOT NULL,state_json TEXT NOT NULL,started_at TEXT DEFAULT CURRENT_TIMESTAMP,finished_at TEXT);
CREATE TABLE IF NOT EXISTS audit_events(id INTEGER PRIMARY KEY AUTOINCREMENT,run_id TEXT NOT NULL,node TEXT NOT NULL,event_type TEXT NOT NULL,payload_json TEXT NOT NULL,created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cache_entries(namespace TEXT NOT NULL,cache_key TEXT NOT NULL,value_json TEXT NOT NULL,expires_at INTEGER NOT NULL,created_at INTEGER NOT NULL,PRIMARY KEY(namespace,cache_key));
CREATE INDEX IF NOT EXISTS idx_cache_expiry ON cache_entries(expires_at);
"""


class SQLiteStore:
    def __init__(self, path: Path):
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    async def initialize(self) -> None:
        await asyncio.to_thread(self._initialize)

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(SCHEMA)

    async def get_customer_evidence(self, customer_id: str) -> list[EvidenceItem]:
        def query():
            with self._connect() as db:
                return db.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
        row = await asyncio.to_thread(query)
        if not row:
            return []
        return [EvidenceItem(evidence_id=f"ev_customer_{row['id']}", source_type="structured", source_ref=f"customers/{row['id']}", title="Customer account", content=f"Customer {row['name']} has account status {row['status']}.", retrieval_score=1, metadata={"customer_id": row["id"]})]

    async def get_customer_profile(self, customer_id: str) -> dict | None:
        def query():
            with self._connect() as db:
                row = db.execute("SELECT id,name,email FROM customers WHERE id=?", (customer_id,)).fetchone()
                return dict(row) if row else None
        return await asyncio.to_thread(query)

    async def list_transaction_evidence(self, customer_id: str) -> list[EvidenceItem]:
        def query():
            with self._connect() as db:
                return db.execute("SELECT * FROM transactions WHERE customer_id=? ORDER BY occurred_at DESC LIMIT 20", (customer_id,)).fetchall()
        rows = await asyncio.to_thread(query)
        return [EvidenceItem(evidence_id=f"ev_txn_{r['id']}", source_type="structured", source_ref=f"transactions/{r['id']}", title="Customer transaction", content=f"{r['currency']} {r['amount_minor']/100:.2f} {r['type']} {r['status']} on {r['occurred_at']} (reference {r['external_ref']}).", occurred_at=r["occurred_at"], retrieval_score=0.9, metadata={"customer_id": customer_id, "transaction_id": r["id"], "amount_minor": r["amount_minor"], "currency": r["currency"], "status": r["status"], "external_ref": r["external_ref"]}) for r in rows]

    async def get_subscription_evidence(self, customer_id: str) -> list[EvidenceItem]:
        def query():
            with self._connect() as db:
                return db.execute("SELECT * FROM subscriptions WHERE customer_id=? ORDER BY started_at DESC LIMIT 1", (customer_id,)).fetchone()
        row = await asyncio.to_thread(query)
        if not row:
            return []
        return [EvidenceItem(evidence_id=f"ev_subscription_{row['id']}", source_type="structured", source_ref=f"subscriptions/{row['id']}", title="Customer subscription", content=f"Plan {row['plan']} is {row['status']}; renewal {row['renewal_at']}; cancelled {row['cancelled_at'] or 'not cancelled'}.", retrieval_score=0.95, metadata={"customer_id": customer_id, "subscription_id": row["id"], "plan": row["plan"], "status": row["status"], "renewal_at": row["renewal_at"], "cancelled_at": row["cancelled_at"]})]

    async def list_refund_evidence(self, customer_id: str) -> list[EvidenceItem]:
        def query():
            with self._connect() as db:
                return db.execute("SELECT * FROM refunds WHERE customer_id=? ORDER BY created_at DESC LIMIT 20", (customer_id,)).fetchall()
        rows = await asyncio.to_thread(query)
        return [EvidenceItem(evidence_id=f"ev_refund_{r['id']}", source_type="structured", source_ref=f"refunds/{r['id']}", title="Refund record", content=f"Refund of USD {r['amount_minor']/100:.2f} is {r['status']} for transaction {r['transaction_id']}.", occurred_at=r["created_at"], retrieval_score=0.9, metadata={"transaction_id": r["transaction_id"], "status": r["status"]}) for r in rows]

    async def list_ticket_evidence(self, customer_id: str) -> list[EvidenceItem]:
        def query():
            with self._connect() as db:
                return db.execute("SELECT * FROM tickets WHERE customer_id=? ORDER BY created_at DESC LIMIT 10", (customer_id,)).fetchall()
        rows = await asyncio.to_thread(query)
        return [EvidenceItem(evidence_id=f"ev_ticket_{r['id']}", source_type="structured", source_ref=f"tickets/{r['id']}", title="Prior support ticket", content=f"{r['category']} ticket is {r['status']}: {r['summary']}", occurred_at=r["created_at"], retrieval_score=0.8, metadata={"customer_id": customer_id, "ticket_id": r["id"], "category": r["category"], "status": r["status"]}) for r in rows]

    async def create_run(self, run_id: str, ticket_id: str, budgets: dict[str, int]) -> None:
        await asyncio.to_thread(self._write, "INSERT INTO workflow_runs(run_id,ticket_id,status,state_json) VALUES(?,?,?,?)", (run_id, ticket_id, "received", json.dumps({"budgets": budgets})))

    async def append_event(self, event: AuditEvent) -> None:
        await asyncio.to_thread(self._write, "INSERT INTO audit_events(run_id,node,event_type,payload_json,created_at) VALUES(?,?,?,?,?)", (event.run_id, event.node, event.event_type, json.dumps(event.payload), event.created_at.isoformat()))

    async def finish_run(self, result: FinalResult) -> None:
        await asyncio.to_thread(self._write, "UPDATE workflow_runs SET status=?,state_json=?,finished_at=CURRENT_TIMESTAMP WHERE run_id=?", (result.status, result.model_dump_json(), result.run_id))

    async def get_run(self, run_id: str) -> dict | None:
        def query():
            with self._connect() as db:
                return db.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
        row = await asyncio.to_thread(query)
        return dict(row) | {"state": json.loads(row["state_json"])} if row else None

    async def get_events(self, run_id: str) -> list[dict]:
        def query():
            with self._connect() as db:
                return db.execute("SELECT * FROM audit_events WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
        return [dict(r) | {"payload": json.loads(r["payload_json"])} for r in await asyncio.to_thread(query)]

    async def execute(self, run_id: str, action: ProposedAction, idempotency_key: str) -> ActionResult:
        action_id = "act_" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:12]
        def write_action():
            with self._connect() as db:
                existing = db.execute("SELECT * FROM mock_actions WHERE idempotency_key=?", (idempotency_key,)).fetchone()
                if existing:
                    return existing, True
                status = "escalated" if action.type == "create_mock_escalation" else "completed"
                db.execute("INSERT INTO mock_actions(id,run_id,type,payload_json,idempotency_key,status) VALUES(?,?,?,?,?,?)", (action_id, run_id, action.type, action.model_dump_json(), idempotency_key, status))
                return db.execute("SELECT * FROM mock_actions WHERE id=?", (action_id,)).fetchone(), False
        row, replay = await asyncio.to_thread(write_action)
        return ActionResult(action_id=row["id"], action_type=row["type"], status=row["status"], idempotent_replay=replay)

    async def get(self, namespace: str, key: str) -> dict | None:
        import time
        def query():
            with self._connect() as db:
                row = db.execute("SELECT value_json,expires_at FROM cache_entries WHERE namespace=? AND cache_key=?", (namespace, key)).fetchone()
                if not row or row["expires_at"] <= int(time.time()):
                    if row:
                        db.execute("DELETE FROM cache_entries WHERE namespace=? AND cache_key=?", (namespace, key))
                    return None
                return json.loads(row["value_json"])
        return await asyncio.to_thread(query)

    async def set(self, namespace: str, key: str, value: dict, ttl_seconds: int) -> None:
        import time
        now = int(time.time())
        await asyncio.to_thread(self._write, "INSERT OR REPLACE INTO cache_entries(namespace,cache_key,value_json,expires_at,created_at) VALUES(?,?,?,?,?)", (namespace, key, json.dumps(value), now + ttl_seconds, now))

    async def prune(self, max_entries: int) -> int:
        import time
        def prune_rows():
            with self._connect() as db:
                before = db.total_changes
                db.execute("DELETE FROM cache_entries WHERE expires_at<=?", (int(time.time()),))
                db.execute("DELETE FROM cache_entries WHERE rowid IN (SELECT rowid FROM cache_entries ORDER BY created_at DESC LIMIT -1 OFFSET ?)", (max_entries,))
                return db.total_changes - before
        return await asyncio.to_thread(prune_rows)

    def _write(self, sql: str, params: tuple) -> None:
        with self._connect() as db:
            db.execute(sql, params)
