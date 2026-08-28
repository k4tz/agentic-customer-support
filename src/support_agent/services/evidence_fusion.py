from __future__ import annotations

import re

from support_agent.domain.models import EvidenceItem


def fuse_and_rerank(items: list[EvidenceItem], question: str, limit: int) -> list[EvidenceItem]:
    terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    unique: dict[str, EvidenceItem] = {}
    for item in items:
        if item.source_ref in unique:
            continue
        overlap = len(terms & set(re.findall(r"[a-z0-9]+", (item.title + " " + item.content).lower())))
        identity_bonus = 0.1 if item.source_type == "structured" else 0.05
        item.rerank_score = min(1.0, 0.55 * item.retrieval_score + min(0.35, overlap * 0.05) + identity_bonus)
        unique[item.source_ref] = item
    return sorted(unique.values(), key=lambda item: item.rerank_score, reverse=True)[:limit]

