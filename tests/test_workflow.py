from pathlib import Path

import pytest

from support_agent.adapters.knowledge import LocalKnowledgeRepository
from support_agent.adapters.sqlite import SQLiteStore
from support_agent.config import Settings
from support_agent.domain.models import TicketInput
from support_agent.workflow.graph import SupportWorkflow
from tests.fakes import ScriptedModel


def workflow(path: Path, model=None) -> SupportWorkflow:
    settings = Settings(customer_data_dsn=path, knowledge_path=Path("data/knowledge"))
    store = SQLiteStore(path)
    return SupportWorkflow(settings, store, LocalKnowledgeRepository(settings.knowledge_path), model or ScriptedModel(), store, store)


@pytest.mark.asyncio
async def test_duplicate_charge_executes_idempotent_mock_refund(seeded_db):
    ticket = TicketInput(ticket_id="ticket_dup_test", customer_id="cus_dup", subject="Duplicate charge", message="I was charged twice; refund the duplicate charge")
    first = await workflow(seeded_db).run(ticket)
    second = await workflow(seeded_db).run(ticket)
    assert first.status == "acted"
    assert first.action_result.action_type == "record_mock_refund"
    assert second.action_result.idempotent_replay is True
    assert first.review.decision == "pass"
    assert any(item.source_type == "structured" for item in first.evidence)
    assert any(item.source_type == "knowledge" for item in first.evidence)
    assert first.budget.model_calls == 4
    assert first.budget.output_tokens == 100


@pytest.mark.asyncio
async def test_missing_identity_escalates_without_retrieval(seeded_db):
    result = await workflow(seeded_db).run(TicketInput(subject="Duplicate charge", message="I was charged twice"))
    assert result.status == "escalated"
    assert result.budget.tool_calls == 0
    assert "identity" in " ".join(result.risk.reasons).lower()


@pytest.mark.asyncio
async def test_high_value_duplicate_escalates(seeded_db):
    result = await workflow(seeded_db).run(TicketInput(customer_id="cus_high", subject="Double billed", message="I was charged twice"))
    assert result.status == "escalated"
    assert "refund.high_value" in result.risk.policy_rule_ids


@pytest.mark.asyncio
async def test_existing_refund_escalates_instead_of_duplicate_action(seeded_db):
    result = await workflow(seeded_db).run(TicketInput(customer_id="cus_refund", subject="Double billed", message="I was charged twice and want a refund"))
    assert result.status == "escalated"


@pytest.mark.asyncio
async def test_review_can_drive_one_targeted_reinvestigation(seeded_db):
    result = await workflow(seeded_db, ScriptedModel(reviews=["investigate", "pass"])).run(
        TicketInput(customer_id="cus_dup", subject="Double billed", message="I was charged twice")
    )
    assert result.status == "acted"
    assert result.budget.iterations == 2
    assert result.budget.model_calls == 7


@pytest.mark.asyncio
async def test_reinvestigation_without_new_evidence_escalates(seeded_db):
    result = await workflow(seeded_db, ScriptedModel(reviews=["investigate", "investigate"])).run(
        TicketInput(customer_id="cus_dup", subject="Double billed", message="I was charged twice")
    )
    assert result.status == "escalated"
    assert "progress" in " ".join(result.review.issues).lower()
