from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from support_agent.domain.models import (
    ActionResult, BudgetUsage, ClassificationExtraction, EvidenceItem, InvestigationPlan, ResolutionDraft,
    ReviewResult, RiskDecision, TicketClassification, TicketExtraction, TicketInput,
)


class WorkflowState(BaseModel):
    run_id: str
    ticket: TicketInput
    classification: TicketClassification | None = None
    extraction: TicketExtraction | None = None
    classification_result: ClassificationExtraction | None = None
    investigation_plan: InvestigationPlan | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    draft: ResolutionDraft | None = None
    review: ReviewResult | None = None
    risk: RiskDecision | None = None
    action_result: ActionResult | None = None
    budget: BudgetUsage = Field(default_factory=BudgetUsage)
    query_fingerprints: set[str] = Field(default_factory=set)
    evidence_fingerprints: set[str] = Field(default_factory=set)
    new_evidence_count: int = 0
    reference_resolution: Literal["pass", "escalate"] | None = None
    status: Literal["received", "investigating", "reviewing", "risk_check", "acted", "escalated", "failed"] = "received"
    errors: list[str] = Field(default_factory=list)
