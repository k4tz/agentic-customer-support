from __future__ import annotations

import argparse
import asyncio
import sqlite3
from pathlib import Path

from support_agent.adapters.sqlite import SQLiteStore


CUSTOMERS = [
    ("cus_dup", "Dina Duplicate", "dina@example.test", "active", "2025-01-01T00:00:00Z"),
    ("cus_legit", "Liam Legit", "liam@example.test", "active", "2025-02-01T00:00:00Z"),
    ("cus_failed", "Faye Failed", "faye@example.test", "active", "2025-03-01T00:00:00Z"),
    ("cus_refund", "Ravi Refund", "ravi@example.test", "active", "2025-04-01T00:00:00Z"),
    ("cus_high", "Hana Highvalue", "hana@example.test", "active", "2025-05-01T00:00:00Z"),
    ("cus_tech", "Tara Technical", "tara@example.test", "active", "2025-06-01T00:00:00Z"),
]

TRANSACTIONS = [
    ("txn_dup_1", "cus_dup", None, 1999, "USD", "subscription", "settled", "2026-08-01T10:30:00Z", "renewal-aug"),
    ("txn_dup_2", "cus_dup", None, 1999, "USD", "subscription", "settled", "2026-08-01T10:31:00Z", "renewal-aug"),
    ("txn_legit_1", "cus_legit", None, 1999, "USD", "subscription", "settled", "2026-08-01T10:30:00Z", "subscription-aug"),
    ("txn_legit_2", "cus_legit", None, 1999, "USD", "purchase", "settled", "2026-08-02T10:30:00Z", "addon-42"),
    ("txn_failed", "cus_failed", None, 1999, "USD", "subscription", "failed", "2026-08-03T10:30:00Z", "renewal-aug"),
    ("txn_refund_1", "cus_refund", None, 1999, "USD", "subscription", "settled", "2026-08-04T10:30:00Z", "renewal-aug"),
    ("txn_refund_2", "cus_refund", None, 1999, "USD", "subscription", "settled", "2026-08-04T10:31:00Z", "renewal-aug"),
    ("txn_high_1", "cus_high", None, 12000, "USD", "subscription", "settled", "2026-08-05T10:30:00Z", "renewal-annual"),
    ("txn_high_2", "cus_high", None, 12000, "USD", "subscription", "settled", "2026-08-05T10:31:00Z", "renewal-annual"),
]


async def seed(path: Path) -> None:
    store = SQLiteStore(path)
    await store.initialize()
    with sqlite3.connect(path) as db:
        db.executemany("INSERT OR REPLACE INTO customers VALUES(?,?,?,?,?)", CUSTOMERS)
        db.executemany("INSERT OR REPLACE INTO transactions VALUES(?,?,?,?,?,?,?,?,?)", TRANSACTIONS)
        db.execute("INSERT OR REPLACE INTO refunds VALUES(?,?,?,?,?,?,?)", ("ref_pending", "txn_refund_2", "cus_refund", 1999, "pending", "duplicate charge", "2026-08-05T00:00:00Z"))
    print(f"Seeded deterministic scenarios into {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=Path("data/support.db"))
    asyncio.run(seed(parser.parse_args().database))

