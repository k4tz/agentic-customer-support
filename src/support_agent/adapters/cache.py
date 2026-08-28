from __future__ import annotations

import hashlib
import json

from support_agent.domain.contracts import CacheRepository, KnowledgeRepository
from support_agent.domain.models import EvidenceItem


def stable_cache_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class CachedKnowledgeRepository:
    """Read-through cache; provenance-bearing evidence remains the cached value."""

    def __init__(self, inner: KnowledgeRepository, cache: CacheRepository, ttl_seconds: int, max_entries: int):
        self.inner = inner
        self.cache = cache
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.last_cache_hit = False

    async def search(self, query: str, limit: int = 5) -> list[EvidenceItem]:
        key = stable_cache_key({"query": query.strip().lower(), "limit": limit, "schema": 1})
        cached = await self.cache.get("knowledge-search", key)
        if cached is not None:
            self.last_cache_hit = True
            return [EvidenceItem.model_validate(item) for item in cached["items"]]
        self.last_cache_hit = False
        items = await self.inner.search(query, limit)
        await self.cache.set("knowledge-search", key, {"items": [item.model_dump(mode="json") for item in items]}, self.ttl_seconds)
        await self.cache.prune(self.max_entries)
        return items
