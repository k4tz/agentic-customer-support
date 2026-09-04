from __future__ import annotations

import argparse
import asyncio
import sqlite3
from pathlib import Path

from support_agent.adapters.sqlite import SQLiteStore


DEMO_CUSTOMER_ID = "cus_demo"

CUSTOMERS = [(DEMO_CUSTOMER_ID, "Manjeet Kumar", "manjeet.kumar@example.test", "active", "2025-01-12T00:00:00Z")]

SUBSCRIPTIONS = [("sub_demo", DEMO_CUSTOMER_ID, "Plus monthly", "active", "2025-01-12T00:00:00Z", "2026-10-01T10:30:00Z", None)]

TRANSACTIONS = [
    ("txn_demo_dup_1", DEMO_CUSTOMER_ID, "sub_demo", 1999, "USD", "subscription", "settled", "2026-09-01T10:30:00Z", "renewal-sep"),
    ("txn_demo_dup_2", DEMO_CUSTOMER_ID, "sub_demo", 1999, "USD", "subscription", "settled", "2026-09-01T10:31:00Z", "renewal-sep"),
    ("txn_demo_purchase", DEMO_CUSTOMER_ID, None, 499, "USD", "purchase", "settled", "2026-08-24T09:15:00Z", "one-time-export"),
    ("txn_demo_failed", DEMO_CUSTOMER_ID, None, 999, "USD", "purchase", "failed", "2026-08-28T14:00:00Z", "addon-payment-attempt"),
    ("txn_demo_pending", DEMO_CUSTOMER_ID, None, 1499, "USD", "purchase", "pending", "2026-09-03T11:00:00Z", "storage-addon"),
]

TICKETS = [
    ("ticket_demo_login", DEMO_CUSTOMER_ID, "technical", "Browser returns to the login screen after sign-in", "resolved", "2026-08-15T10:00:00Z", "2026-08-15T11:20:00Z"),
    ("ticket_demo_billing", DEMO_CUSTOMER_ID, "billing", "Asked when the monthly plan renews", "resolved", "2026-08-01T10:00:00Z", "2026-08-01T10:25:00Z"),
]


async def seed(path: Path) -> None:
    store = SQLiteStore(path)
    await store.initialize()
    with sqlite3.connect(path) as db:
        db.executescript("""
            DELETE FROM audit_events;
            DELETE FROM workflow_runs;
            DELETE FROM mock_actions;
            DELETE FROM cache_entries;
            DELETE FROM refunds;
            DELETE FROM tickets;
            DELETE FROM transactions;
            DELETE FROM subscriptions;
            DELETE FROM customers;
        """)
        db.executemany("INSERT INTO customers VALUES(?,?,?,?,?)", CUSTOMERS)
        db.executemany("INSERT INTO subscriptions VALUES(?,?,?,?,?,?,?)", SUBSCRIPTIONS)
        db.executemany("INSERT INTO transactions VALUES(?,?,?,?,?,?,?,?,?)", TRANSACTIONS)
        db.executemany("INSERT INTO tickets VALUES(?,?,?,?,?,?,?)", TICKETS)
    print(f"Seeded demo customer {DEMO_CUSTOMER_ID} into {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=Path("data/support.db"))
    asyncio.run(seed(parser.parse_args().database))
