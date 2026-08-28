from pathlib import Path

import pytest

from support_agent.adapters.cache import CachedKnowledgeRepository
from support_agent.adapters.knowledge import FaissKnowledgeRepository
from support_agent.adapters.sqlite import SQLiteStore


@pytest.mark.asyncio
async def test_knowledge_cache_is_read_through_and_tracks_hits(tmp_path, knowledge_index):
    store = SQLiteStore(tmp_path / "cache.db")
    await store.initialize()
    cached = CachedKnowledgeRepository(FaissKnowledgeRepository(knowledge_index), store, ttl_seconds=300, max_entries=10)

    first = await cached.search("duplicate charge refund")
    assert first
    assert cached.last_cache_hit is False

    second = await cached.search("duplicate charge refund")
    assert [item.evidence_id for item in second] == [item.evidence_id for item in first]
    assert cached.last_cache_hit is True


@pytest.mark.asyncio
async def test_expired_cache_entry_is_not_returned(tmp_path):
    store = SQLiteStore(tmp_path / "cache.db")
    await store.initialize()
    await store.set("test", "key", {"value": 1}, ttl_seconds=-1)
    assert await store.get("test", "key") is None
