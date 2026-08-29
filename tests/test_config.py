from __future__ import annotations

import pytest

from support_agent.config import Settings


def test_langsmith_tracing_requires_api_key():
    with pytest.raises(ValueError, match="LANGSMITH_API_KEY"):
        Settings(langsmith_tracing=True, langsmith_api_key=None).validate()


def test_langsmith_tracing_accepts_named_project_and_api_key():
    Settings(langsmith_tracing=True, langsmith_api_key="test-key", langsmith_project="support-tests").validate()
