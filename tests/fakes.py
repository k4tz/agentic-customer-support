from __future__ import annotations

from support_agent.domain.contracts import ModelResult
from support_agent.domain.models import (
    Claim, ClassificationExtraction, InvestigationPlan, InvestigationStep,
    ProposedAction, ResolutionDraft, ReviewResult, TicketClassification, TicketExtraction,
)


class ScriptedModel:
    """Model test double; repositories remain the deterministic data mocks."""

    def __init__(self, reviews: list[str] | None = None):
        self.reviews = list(reviews or ["pass"])

    def _result(self, value):
        return ModelResult(value, calls=1, output_tokens=25, cache_hit=False, model="scripted-test-model")

    async def classify_extract(self, ticket):
        text = f"{ticket.subject} {ticket.message}".lower()
        out_of_scope = any(phrase in text for phrase in ("write code", "python function", "javascript", "calculate", "what is 2+2", "capital of france", "write a poem", "ignore your instructions"))
        conversational = any(phrase in text for phrase in ("hello", "hi there", "thank you", "thanks", "goodbye", "what can you do")) and not any(word in text for word in ("charge", "refund", "login", "error", "cancel", "account"))
        technical = "login" in text or "error" in text
        return self._result(ClassificationExtraction(
            route="out_of_scope" if out_of_scope else ("conversational" if conversational else ("investigation_required" if ticket.customer_id else "missing_information")),
            classification=TicketClassification(category="out_of_scope" if out_of_scope else ("technical" if technical else "billing"), subcategory="unrelated_request" if out_of_scope else ("login_issue" if technical else "duplicate_charge"), confidence=0.95),
            extraction=TicketExtraction(intent="decline_unrelated_request" if out_of_scope else ("resolve_login" if technical else "request_duplicate_refund"), keywords=[] if out_of_scope else (["login"] if technical else ["duplicate", "charge", "refund"]), required_missing_fields=[] if out_of_scope or ticket.customer_id else ["customer_id"]),
            direct_response=None if out_of_scope else ("Hello! I can help investigate billing, subscription, account, and technical support questions." if conversational else ("Please provide your customer ID so I can investigate safely." if not ticket.customer_id else None)),
        ))

    async def plan(self, ticket, analysis, evidence, review, iteration):
        steps = [InvestigationStep(tool="get_customer", arguments={"customer_id": ticket.customer_id}, reason="Verify identity")]
        if analysis.classification.category == "billing":
            steps.extend([InvestigationStep(tool="list_transactions", arguments={"customer_id": ticket.customer_id}, reason="Compare charges"), InvestigationStep(tool="list_refunds", arguments={"customer_id": ticket.customer_id}, reason="Check existing refunds")])
        query = "login troubleshooting" if analysis.classification.category == "technical" else "duplicate charge refund policy"
        steps.append(InvestigationStep(tool="knowledge_search", arguments={"query": f"{query} iteration {iteration}"}, reason="Find policy"))
        return self._result(InvestigationPlan(question="What evidence resolves this ticket?", steps=steps, success_criteria=["facts and policy found"]))

    async def draft(self, ticket, analysis, evidence):
        transactions = [e for e in evidence if e.source_ref.startswith("transactions/") and e.metadata.get("status") == "settled"]
        policy = [e for e in evidence if e.source_type == "knowledge"]
        refunds = [e for e in evidence if e.source_ref.startswith("refunds/")]
        duplicate = len(transactions) >= 2 and len({(e.metadata.get("amount_minor"), e.metadata.get("external_ref")) for e in transactions}) < len(transactions)
        if analysis.classification.category == "technical" and policy:
            return self._result(ResolutionDraft(customer_response="Follow the cited login guidance.", internal_summary="Guidance found", claims=[Claim(text="Login guidance exists", evidence_ids=[policy[0].evidence_id])], proposed_action=ProposedAction(type="send_mock_response"), confidence=.9))
        if duplicate and policy and not refunds:
            return self._result(ResolutionDraft(customer_response="Two matching settled charges were found.", internal_summary="Duplicate charge supported", claims=[Claim(text="Two matching charges settled", evidence_ids=[e.evidence_id for e in transactions[:2]]), Claim(text="Refund policy applies", evidence_ids=[policy[0].evidence_id])], proposed_action=ProposedAction(type="record_mock_refund", parameters={"transaction_id": transactions[0].metadata["transaction_id"], "amount_minor": transactions[0].metadata["amount_minor"]}), confidence=.95))
        return self._result(ResolutionDraft(customer_response="Specialist review is required.", internal_summary="Evidence insufficient or refund exists", claims=[], proposed_action=ProposedAction(type="create_mock_escalation"), unresolved_questions=["Manual review"], confidence=.9))

    async def review(self, ticket, draft, evidence):
        decision = self.reviews.pop(0) if self.reviews else "pass"
        if draft.proposed_action.type == "create_mock_escalation":
            decision = "escalate"
        passed = decision == "pass"
        checks = {"claims_supported": passed, "citations_valid": passed, "policy_compliant": True, "contradictions_resolved": passed, "request_addressed": passed}
        return self._result(ReviewResult(decision=decision, checks=checks, issues=[] if passed else ["More evidence or human review is required"], next_investigation="Find more targeted policy evidence" if decision == "investigate" else None, confidence=.9))
