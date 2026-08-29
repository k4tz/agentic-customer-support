from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TicketInput(BaseModel):
    ticket_id: str = Field(default_factory=lambda: f"ticket_{uuid4().hex[:12]}")
    customer_id: str | None = None
    subject: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=10_000)


class TicketClassification(BaseModel):
    category: Literal["billing", "subscription", "technical", "account", "general", "conversational", "greeting", "out_of_scope"]
    subcategory: str
    urgency: Literal["low", "normal", "high"] = "normal"
    sentiment: Literal["neutral", "frustrated", "angry"] = "neutral"
    confidence: float = Field(ge=0, le=1)


class TicketExtraction(BaseModel):
    intent: str
    transaction_id: str | None = None
    keywords: list[str] = Field(default_factory=list)
    required_missing_fields: list[str] = Field(default_factory=list)


class ClassificationExtraction(BaseModel):
    route: Literal["conversational", "investigation_required", "missing_information", "out_of_scope"]
    classification: TicketClassification
    extraction: TicketExtraction
    direct_response: str | None = None


class InvestigationStep(BaseModel):
    tool: Literal["get_customer", "get_active_subscription", "list_transactions", "list_refunds", "list_recent_tickets", "knowledge_search"]
    arguments: dict[str, Any]
    reason: str


class InvestigationPlan(BaseModel):
    question: str
    steps: list[InvestigationStep]
    success_criteria: list[str]


class EvidenceItem(BaseModel):
    evidence_id: str
    source_type: Literal["structured", "knowledge"]
    source_ref: str
    title: str
    content: str
    occurred_at: datetime | None = None
    retrieval_score: float = Field(default=0.0, ge=0, le=1)
    rerank_score: float = Field(default=0.0, ge=0, le=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Claim(BaseModel):
    text: str
    evidence_ids: list[str]


class ProposedAction(BaseModel):
    type: Literal["send_mock_response", "record_mock_refund", "add_mock_ticket_note", "create_mock_escalation"] = Field(validation_alias=AliasChoices("type", "action_type"))
    parameters: dict[str, Any] = Field(default_factory=dict)


class ResolutionDraft(BaseModel):
    customer_response: str
    internal_summary: str
    claims: list[Claim]
    proposed_action: ProposedAction
    unresolved_questions: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)


class ReviewResult(BaseModel):
    decision: Literal["pass", "investigate", "escalate"]
    checks: dict[str, bool]
    issues: list[str] = Field(default_factory=list)
    next_investigation: str | None = None
    confidence: float = Field(ge=0, le=1)


class RiskDecision(BaseModel):
    level: Literal["low", "medium", "high"]
    decision: Literal["execute", "escalate"]
    reasons: list[str]
    policy_rule_ids: list[str]
    allowed_action: str


class ActionResult(BaseModel):
    action_id: str
    action_type: str
    status: Literal["completed", "escalated"]
    mock: bool = True
    idempotent_replay: bool = False


class BudgetUsage(BaseModel):
    iterations: int = 0
    tool_calls: int = 0
    retrieved_items: int = 0
    model_calls: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


class ModelCallPolicy(BaseModel):
    max_output_tokens: int = Field(gt=0)
    timeout_seconds: int = Field(gt=0)
    max_calls: int = Field(gt=0)
    max_repair_attempts: int = Field(ge=0, le=3)
    temperature: float = Field(ge=0, le=2)


class ModelRiskSignals(BaseModel):
    minimum_level: Literal["low", "medium", "high"] = "low"
    signals: list[str] = Field(default_factory=list)


class FinalResult(BaseModel):
    run_id: str
    ticket_id: str
    route: Literal["conversational", "investigation_required", "missing_information", "out_of_scope"] | None = None
    classification: TicketClassification | None = None
    status: Literal["acted", "escalated", "failed"]
    answer: str
    evidence: list[EvidenceItem]
    review: ReviewResult
    risk: RiskDecision
    action_result: ActionResult
    budget: BudgetUsage


class AuditEvent(BaseModel):
    run_id: str
    node: str
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
