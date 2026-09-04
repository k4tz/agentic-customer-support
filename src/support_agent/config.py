from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    customer_data_backend: str = "sqlite"
    customer_data_dsn: Path = Path("data/support.db")
    demo_customer_id: str = "cus_demo"
    knowledge_backend: str = "faiss"
    knowledge_path: Path = Path("data/knowledge")
    knowledge_index_path: Path = Path("data/faiss_index")
    knowledge_top_k: int = 5
    model_provider: str = "local"
    model_name: str = "qwen3:8b"
    model_base_url: str | None = "http://localhost:11434/v1"
    model_api_key: str = "local-development-key"
    model_structured_method: str = "json_schema"
    action_backend: str = "mock"
    audit_backend: str = "sqlite"
    max_iterations: int = 3
    max_tool_calls: int = 8
    max_retrieved_items: int = 30
    max_reranked_items: int = 8
    max_action_amount_minor: int = 5000
    cache_backend: str = "sqlite"
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 1000
    model_max_output_tokens: int = 1200
    model_timeout_seconds: int = 20
    model_max_calls: int = 10
    model_max_repair_attempts: int = 1
    model_temperature: float = 0.0
    model_cache_enabled: bool = True
    max_ticket_characters: int = 10_000
    max_evidence_characters: int = 16_000
    max_response_characters: int = 6_000
    graph_recursion_limit: int = 30
    langsmith_tracing: bool = False
    langsmith_project: str = "agentic-customer-support"
    langsmith_api_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            customer_data_backend=os.getenv("CUSTOMER_DATA_BACKEND", "sqlite"),
            customer_data_dsn=Path(os.getenv("CUSTOMER_DATA_DSN", "data/support.db")),
            demo_customer_id=os.getenv("DEMO_CUSTOMER_ID", "cus_demo"),
            knowledge_backend=os.getenv("KNOWLEDGE_BACKEND", "faiss"),
            knowledge_path=Path(os.getenv("KNOWLEDGE_PATH", "data/knowledge")),
            knowledge_index_path=Path(os.getenv("KNOWLEDGE_INDEX_PATH", "data/faiss_index")),
            knowledge_top_k=int(os.getenv("KNOWLEDGE_TOP_K", "5")),
            model_provider=os.getenv("MODEL_PROVIDER", "local"),
            model_name=os.getenv("MODEL_NAME", "qwen3:8b"),
            model_base_url=os.getenv("MODEL_BASE_URL", "http://localhost:11434/v1") or None,
            model_api_key=os.getenv("MODEL_API_KEY", "local-development-key"),
            model_structured_method=os.getenv("MODEL_STRUCTURED_METHOD", "json_schema"),
            action_backend=os.getenv("ACTION_BACKEND", "mock"),
            audit_backend=os.getenv("AUDIT_BACKEND", "sqlite"),
            max_iterations=int(os.getenv("MAX_ITERATIONS", "3")),
            max_tool_calls=int(os.getenv("MAX_TOOL_CALLS", "8")),
            max_retrieved_items=int(os.getenv("MAX_RETRIEVED_ITEMS", "30")),
            max_reranked_items=int(os.getenv("MAX_RERANKED_ITEMS", "8")),
            max_action_amount_minor=int(os.getenv("MAX_ACTION_AMOUNT_MINOR", "5000")),
            cache_backend=os.getenv("CACHE_BACKEND", "sqlite"),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "300")),
            cache_max_entries=int(os.getenv("CACHE_MAX_ENTRIES", "1000")),
            model_max_output_tokens=int(os.getenv("MODEL_MAX_OUTPUT_TOKENS", "1200")),
            model_timeout_seconds=int(os.getenv("MODEL_TIMEOUT_SECONDS", "20")),
            model_max_calls=int(os.getenv("MODEL_MAX_CALLS", "10")),
            model_max_repair_attempts=int(os.getenv("MODEL_MAX_REPAIR_ATTEMPTS", "1")),
            model_temperature=float(os.getenv("MODEL_TEMPERATURE", "0")),
            model_cache_enabled=os.getenv("MODEL_CACHE_ENABLED", "true").lower() in {"1", "true", "yes"},
            max_ticket_characters=int(os.getenv("MAX_TICKET_CHARACTERS", "10000")),
            max_evidence_characters=int(os.getenv("MAX_EVIDENCE_CHARACTERS", "16000")),
            max_response_characters=int(os.getenv("MAX_RESPONSE_CHARACTERS", "6000")),
            graph_recursion_limit=int(os.getenv("GRAPH_RECURSION_LIMIT", "30")),
            langsmith_tracing=os.getenv("LANGSMITH_TRACING", "false").lower() in {"1", "true", "yes"},
            langsmith_project=os.getenv("LANGSMITH_PROJECT", "agentic-customer-support"),
            langsmith_api_key=os.getenv("LANGSMITH_API_KEY") or None,
        )

    def validate(self) -> None:
        expected = {
            "customer_data_backend": (self.customer_data_backend, {"sqlite"}),
            "knowledge_backend": (self.knowledge_backend, {"faiss"}),
            "model_provider": (self.model_provider, {"local", "openai"}),
            "action_backend": (self.action_backend, {"mock"}),
            "audit_backend": (self.audit_backend, {"sqlite"}),
            "cache_backend": (self.cache_backend, {"sqlite", "none"}),
        }
        for name, (value, allowed) in expected.items():
            if value not in allowed:
                raise ValueError(f"Unsupported {name}={value!r}; expected one of {sorted(allowed)}")
        if min(self.max_iterations, self.max_tool_calls, self.max_retrieved_items, self.max_reranked_items) < 1:
            raise ValueError("Workflow budgets must be positive")
        if self.knowledge_top_k < 1:
            raise ValueError("KNOWLEDGE_TOP_K must be positive")
        if min(self.model_max_output_tokens, self.model_timeout_seconds, self.model_max_calls, self.max_ticket_characters, self.max_evidence_characters, self.max_response_characters, self.graph_recursion_limit) < 1:
            raise ValueError("Model, content, and graph controls must be positive")
        if not 0 <= self.model_temperature <= 2:
            raise ValueError("MODEL_TEMPERATURE must be between 0 and 2")
        if not self.model_name.strip():
            raise ValueError("MODEL_NAME must not be empty")
        if self.model_provider == "openai" and not self.model_api_key:
            raise ValueError("MODEL_API_KEY is required for MODEL_PROVIDER=openai")
        if self.model_structured_method not in {"json_schema", "function_calling", "json_mode"}:
            raise ValueError("MODEL_STRUCTURED_METHOD must be json_schema, function_calling, or json_mode")
        if self.langsmith_tracing and not self.langsmith_api_key:
            raise ValueError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING=true")
        if self.langsmith_tracing and not self.langsmith_project.strip():
            raise ValueError("LANGSMITH_PROJECT must not be empty when tracing is enabled")
