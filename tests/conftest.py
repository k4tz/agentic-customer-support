from __future__ import annotations

from pathlib import Path

import pytest_asyncio
import pytest

from scripts.seed_data import seed
from support_agent.adapters.knowledge import build_faiss_index


@pytest_asyncio.fixture
async def seeded_db(tmp_path):
    path = tmp_path / "support.db"
    await seed(path)
    return path


@pytest.fixture
def knowledge_index(tmp_path):
    path = tmp_path / "faiss_index"
    build_faiss_index(Path("data/knowledge"), path)
    return path
