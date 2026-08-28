from __future__ import annotations

from functools import lru_cache

from support_agent.adapters.knowledge import FaissKnowledgeRepository
from support_agent.adapters.cache import CachedKnowledgeRepository
from support_agent.adapters.sqlite import SQLiteStore
from support_agent.adapters.models import OpenAICompatibleModelGateway
from support_agent.config import Settings
from support_agent.workflow.graph import SupportWorkflow


@lru_cache
def get_settings() -> Settings:
    settings = Settings.from_env()
    settings.validate()
    return settings


@lru_cache
def get_store() -> SQLiteStore:
    return SQLiteStore(get_settings().customer_data_dsn)


def get_workflow() -> SupportWorkflow:
    settings = get_settings()
    store = get_store()
    knowledge = FaissKnowledgeRepository(settings.knowledge_index_path, top_k=settings.knowledge_top_k)
    if settings.cache_backend == "sqlite":
        knowledge = CachedKnowledgeRepository(knowledge, store, settings.cache_ttl_seconds, settings.cache_max_entries)
    model = OpenAICompatibleModelGateway(settings, store if settings.cache_backend == "sqlite" else None)
    return SupportWorkflow(settings, store, knowledge, model, store, store)
