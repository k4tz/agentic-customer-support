from __future__ import annotations

import pytest_asyncio

from scripts.seed_data import seed


@pytest_asyncio.fixture
async def seeded_db(tmp_path):
    path = tmp_path / "support.db"
    await seed(path)
    return path
