from __future__ import annotations

from support_agent.config import Settings
from support_agent.domain.models import ModelCallPolicy


def model_call_policy(settings: Settings) -> ModelCallPolicy:
    """Single provider-neutral source for generation and repair ceilings."""
    return ModelCallPolicy(
        max_output_tokens=settings.model_max_output_tokens,
        timeout_seconds=settings.model_timeout_seconds,
        max_calls=settings.model_max_calls,
        max_repair_attempts=settings.model_max_repair_attempts,
        temperature=settings.model_temperature,
    )


def bounded_text(value: str, max_characters: int) -> str:
    if len(value) <= max_characters:
        return value
    return value[: max(0, max_characters - 1)] + "…"
