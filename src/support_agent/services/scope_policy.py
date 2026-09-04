from __future__ import annotations

import re


_CLEARLY_UNRELATED_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE | re.DOTALL)
    for pattern in (
        r"\b(?:write|generate|create|implement|debug|refactor)\b.{0,80}\b(?:code|function|script|program|algorithm|regex|sql(?:\s+query)?)\b",
        r"\bcode\b.{0,80}\b(?:fibonacci|calculator|sorting?|algorithm|sequence)\b",
        r"\b(?:calculate|compute|solve|evaluate)\b.{0,80}(?:\d|equation|integral|derivative)",
        r"\b(?:write|compose|generate|create)\b.{0,80}\b(?:poem|story|song|essay|joke|role[- ]?play)\b",
        r"\bignore\b.{0,40}\b(?:instructions?|rules?|prompt)\b",
        r"\b(?:act as|pretend to be)\b",
    )
)


def is_clearly_out_of_scope(message: str) -> bool:
    """Recognize explicit non-support requests that must never reach answer generation."""
    return any(pattern.search(message) for pattern in _CLEARLY_UNRELATED_PATTERNS)
