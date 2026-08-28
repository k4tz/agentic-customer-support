from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import yaml
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from support_agent.domain.models import EvidenceItem


class DeterministicSupportEmbeddings(Embeddings):
    """Reproducible reference embeddings with support-domain concept normalization."""

    dimensions = 384
    concepts = {
        "charged": "charge", "charging": "charge", "billed": "charge", "billing": "charge",
        "twice": "duplicate", "double": "duplicate", "duplicated": "duplicate",
        "reimburse": "refund", "reimbursement": "refund", "moneyback": "refund",
        "signin": "login", "sign-in": "login", "password": "login", "credentials": "login",
        "terminate": "cancel", "cancellation": "cancel", "cancelled": "cancel", "stopped": "cancel", "stop": "cancel",
        "renewed": "renewal", "renews": "renewal", "subscription": "plan",
        "declined": "failed", "unsuccessful": "failed", "pending": "processing",
        "locked": "security", "compromised": "security", "fraud": "security",
    }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())
        tokens = [self.concepts.get(token, token) for token in raw]
        features = tokens + [f"{left}_{right}" for left, right in zip(tokens, tokens[1:])]
        vector = [0.0] * self.dimensions
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def load_knowledge_documents(root: Path) -> list[Document]:
    documents: list[Document] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    for path in sorted(root.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        metadata, content = _parse_markdown(text)
        base = Document(page_content=content, metadata={**metadata, "source_file": path.name})
        for index, chunk in enumerate(splitter.split_documents([base])):
            chunk.metadata["chunk_id"] = index
            documents.append(chunk)
    if not documents:
        raise ValueError(f"No Markdown knowledge documents found in {root}")
    return documents


def build_faiss_index(root: Path, index_path: Path, embeddings: Embeddings | None = None) -> int:
    documents = load_knowledge_documents(root)
    index_path.mkdir(parents=True, exist_ok=True)
    FAISS.from_documents(documents, embeddings or DeterministicSupportEmbeddings()).save_local(str(index_path))
    return len(documents)


class FaissKnowledgeRepository:
    def __init__(self, index_path: Path, *, top_k: int = 5, embeddings: Embeddings | None = None):
        if not (index_path / "index.faiss").exists() or not (index_path / "index.pkl").exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}; run scripts/seed_knowledge.py")
        self.top_k = top_k
        # The index is built locally from repository-controlled documents. Never enable
        # pickle deserialization for an index obtained from an untrusted source.
        self.store = FAISS.load_local(str(index_path), embeddings or DeterministicSupportEmbeddings(), allow_dangerous_deserialization=True)

    async def search(self, query: str, limit: int = 5) -> list[EvidenceItem]:
        results = await self.store.asimilarity_search_with_score(query, k=min(limit, self.top_k))
        hits = []
        for document, distance in results:
            metadata = dict(document.metadata)
            document_id = str(metadata.get("id", Path(str(metadata.get("source_file", "document"))).stem))
            chunk_id = int(metadata.get("chunk_id", 0))
            hits.append(EvidenceItem(
                evidence_id=f"ev_doc_{document_id}_{chunk_id}",
                source_type="knowledge",
                source_ref=f"knowledge/{metadata.get('source_file', document_id)}#chunk-{chunk_id}",
                title=str(metadata.get("title", document_id)),
                content=document.page_content,
                retrieval_score=max(0.0, min(1.0, 1.0 / (1.0 + float(distance)))),
                metadata=metadata,
            ))
        return hits


def _parse_markdown(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text.strip()
    parts = text.split("---", 2)
    metadata = yaml.safe_load(parts[1]) or {}
    return metadata, parts[2].strip()
