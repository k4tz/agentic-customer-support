from __future__ import annotations

import pytest

from support_agent.adapters.knowledge import FaissKnowledgeRepository


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected_id"),
    [
        ("I got billed two times for the same renewal", "refund-policy"),
        ("my sign in credentials keep failing", "login-troubleshooting"),
        ("I stopped my plan before it renewed", "cancellation-policy"),
        ("the bank shows an unsuccessful payment authorization", "failed-payment-guide"),
        ("someone may have taken over my account", "account-security"),
    ],
)
async def test_faiss_semantic_search_finds_seeded_guidance(knowledge_index, query, expected_id):
    hits = await FaissKnowledgeRepository(knowledge_index).search(query, limit=3)
    assert expected_id in {hit.metadata.get("id") for hit in hits}
