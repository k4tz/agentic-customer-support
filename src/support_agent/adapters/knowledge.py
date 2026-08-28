from __future__ import annotations

import re
from pathlib import Path

from support_agent.domain.models import EvidenceItem


class LocalKnowledgeRepository:
    def __init__(self, root: Path):
        self.root = root

    async def search(self, query: str, limit: int = 5) -> list[EvidenceItem]:
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        hits: list[EvidenceItem] = []
        for path in sorted(self.root.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            words = set(re.findall(r"[a-z0-9]+", text.lower()))
            overlap = len(terms & words)
            if not overlap:
                continue
            meta = self._front_matter(text)
            score = min(1.0, overlap / max(1, len(terms)))
            hits.append(EvidenceItem(evidence_id=f"ev_doc_{meta.get('id', path.stem)}", source_type="knowledge", source_ref=f"knowledge/{path.name}", title=meta.get("title", path.stem), content=text.split("---", 2)[-1].strip(), retrieval_score=score, metadata=meta))
        return sorted(hits, key=lambda h: h.retrieval_score, reverse=True)[:limit]

    @staticmethod
    def _front_matter(text: str) -> dict[str, str]:
        if not text.startswith("---"):
            return {}
        block = text.split("---", 2)[1]
        return {key.strip(): value.strip() for line in block.splitlines() if ":" in line for key, value in [line.split(":", 1)]}

