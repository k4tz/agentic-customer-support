from __future__ import annotations

import hashlib
import json
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from support_agent.config import Settings
from support_agent.domain.contracts import CacheRepository, ModelResult
from support_agent.domain.models import ClassificationExtraction, EvidenceItem, InvestigationPlan, ResolutionDraft, ReviewResult, TicketInput
from support_agent.services.prompts import SYSTEM, classification_prompt, drafting_prompt, planning_prompt, review_prompt

T = TypeVar("T", bound=BaseModel)


class OpenAICompatibleModelGateway:
    """One adapter for local OpenAI-compatible servers and OpenAI production APIs."""

    def __init__(self, settings: Settings, cache: CacheRepository | None = None):
        self.settings = settings
        self.cache = cache
        self.client = ChatOpenAI(
            model=settings.model_name,
            api_key=settings.model_api_key,
            base_url=settings.model_base_url if settings.model_provider == "local" else None,
            temperature=settings.model_temperature,
            timeout=settings.model_timeout_seconds,
            max_tokens=settings.model_max_output_tokens,
            max_retries=0,
        )

    async def classify_extract(self, ticket: TicketInput) -> ModelResult[ClassificationExtraction]:
        return await self._invoke("classify_extract", ClassificationExtraction, classification_prompt(ticket))

    async def plan(self, ticket: TicketInput, analysis: ClassificationExtraction, evidence: list[EvidenceItem], review: ReviewResult | None, iteration: int) -> ModelResult[InvestigationPlan]:
        return await self._invoke("plan", InvestigationPlan, planning_prompt(ticket, analysis, evidence, review, iteration))

    async def draft(self, ticket: TicketInput, analysis: ClassificationExtraction, evidence: list[EvidenceItem]) -> ModelResult[ResolutionDraft]:
        return await self._invoke("draft", ResolutionDraft, drafting_prompt(ticket, analysis, evidence))

    async def review(self, ticket: TicketInput, draft: ResolutionDraft, evidence: list[EvidenceItem]) -> ModelResult[ReviewResult]:
        return await self._invoke("review", ReviewResult, review_prompt(ticket, draft, evidence))

    async def _invoke(self, node: str, schema: type[T], prompt: str) -> ModelResult[T]:
        cache_payload = {"node": node, "model": self.settings.model_name, "method": self.settings.model_structured_method, "schema": schema.model_json_schema(), "prompt": prompt, "temperature": self.settings.model_temperature, "version": 1}
        cache_key = hashlib.sha256(json.dumps(cache_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if self.cache and self.settings.model_cache_enabled:
            cached = await self.cache.get("model-response", cache_key)
            if cached is not None:
                return ModelResult(schema.model_validate(cached["value"]), calls=0, output_tokens=0, cache_hit=True, model=self.settings.model_name)

        attempts = 1 + self.settings.model_max_repair_attempts
        last_error: Exception | None = None
        for attempt in range(attempts):
            current = prompt if not last_error else f"{prompt}\nYour previous output failed validation: {last_error}. Return a corrected object."
            try:
                runnable = self.client.with_structured_output(schema, method=self.settings.model_structured_method, include_raw=True)
                response = await runnable.ainvoke([SystemMessage(content=SYSTEM), HumanMessage(content=current)])
                if response.get("parsing_error"):
                    raise ValueError(str(response["parsing_error"]))
                value = schema.model_validate(response["parsed"])
                usage = getattr(response.get("raw"), "usage_metadata", None) or {}
                output_tokens = int(usage.get("output_tokens", 0))
                if self.cache and self.settings.model_cache_enabled:
                    await self.cache.set("model-response", cache_key, {"value": value.model_dump(mode="json")}, self.settings.cache_ttl_seconds)
                    await self.cache.prune(self.settings.cache_max_entries)
                return ModelResult(value, calls=attempt + 1, output_tokens=output_tokens, cache_hit=False, model=self.settings.model_name)
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"Structured model output failed for {node} after {attempts} attempt(s): {last_error}") from last_error
