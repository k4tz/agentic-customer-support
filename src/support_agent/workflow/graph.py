from __future__ import annotations

import hashlib
import json
from typing import Awaitable, Callable, TypedDict, TypeVar
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from support_agent.config import Settings
from support_agent.domain.contracts import ActionGateway, AuditRepository, CustomerDataRepository, KnowledgeRepository, ModelGateway, ModelResult
from support_agent.domain.models import AuditEvent, ClassificationExtraction, FinalResult, ProposedAction, ResolutionDraft, ReviewResult, TicketInput
from support_agent.services.evidence_fusion import fuse_and_rerank
from support_agent.services.model_controls import bounded_text, model_call_policy
from support_agent.services.risk_policy import assess_risk
from support_agent.workflow.state import WorkflowState

T = TypeVar("T", bound=BaseModel)


class GraphState(TypedDict):
    workflow: WorkflowState
    result: FinalResult | None


class SupportWorkflow:
    def __init__(self, settings: Settings, customer_data: CustomerDataRepository, knowledge: KnowledgeRepository, model: ModelGateway, actions: ActionGateway, audit: AuditRepository):
        self.settings, self.customer_data, self.knowledge = settings, customer_data, knowledge
        self.model, self.actions, self.audit = model, actions, audit
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(GraphState)
        nodes = {"intake": self._intake, "classify_extract": self._classify, "missing_identity": self._missing_identity, "plan": self._plan, "retrieve": self._retrieve, "draft": self._draft, "review": self._review, "risk": self._risk, "act": self._act, "finalize": self._finalize}
        for name, node in nodes.items():
            builder.add_node(name, node)
        builder.add_edge(START, "intake")
        builder.add_edge("intake", "classify_extract")
        builder.add_conditional_edges("classify_extract", self._after_classify, {"missing_identity": "missing_identity", "plan": "plan", "risk": "risk"})
        builder.add_edge("missing_identity", "risk")
        builder.add_conditional_edges("plan", lambda s: "risk" if s["workflow"].errors else "retrieve", {"retrieve": "retrieve", "risk": "risk"})
        builder.add_edge("retrieve", "draft")
        builder.add_edge("draft", "review")
        builder.add_conditional_edges("review", self._after_review, {"plan": "plan", "risk": "risk"})
        builder.add_edge("risk", "act")
        builder.add_edge("act", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=InMemorySaver())

    async def run(self, ticket: TicketInput) -> FinalResult:
        if len(ticket.subject) + len(ticket.message) > self.settings.max_ticket_characters:
            raise ValueError(f"Ticket content exceeds MAX_TICKET_CHARACTERS={self.settings.max_ticket_characters}")
        state = WorkflowState(run_id=f"run_{uuid4().hex}", ticket=ticket)
        budgets = {"iterations": self.settings.max_iterations, "tool_calls": self.settings.max_tool_calls, "retrieved_items": self.settings.max_retrieved_items, "model_calls": self.settings.model_max_calls}
        await self.audit.create_run(state.run_id, ticket.ticket_id, budgets)
        output = await self.graph.ainvoke({"workflow": state, "result": None}, {"configurable": {"thread_id": state.run_id}, "recursion_limit": self.settings.graph_recursion_limit})
        return output["result"]

    async def _intake(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._event(state, "intake", "completed", {"customer_id_present": bool(state.ticket.customer_id), "output_controls": model_call_policy(self.settings).model_dump(mode="json")})
        return {"workflow": state}

    async def _classify(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        try:
            result = await self._model(state, "classify_extract", lambda: self.model.classify_extract(state.ticket))
            state.classification, state.extraction = result.value.classification, result.value.extraction
            if not state.ticket.customer_id and "customer_id" not in state.extraction.required_missing_fields:
                state.extraction.required_missing_fields.append("customer_id")
            await self._event(state, "classify_extract", "completed", {"category": state.classification.category, "intent": state.extraction.intent, "model": result.model})
        except Exception as exc:
            await self._fail(state, "classify_extract", exc)
        return {"workflow": state}

    @staticmethod
    def _after_classify(gs: GraphState) -> str:
        state = gs["workflow"]
        if state.errors:
            return "risk"
        return "missing_identity" if state.extraction.required_missing_fields else "plan"

    async def _missing_identity(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        self._escalate(state, "Customer identity is required before account-specific investigation.")
        await self._event(state, "review", "completed", state.review.model_dump(mode="json"))
        return {"workflow": state}

    async def _plan(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        try:
            result = await self._model(state, "plan", lambda: self.model.plan(state.ticket, self._analysis(state), state.evidence, state.review, state.budget.iterations + 1))
            state.investigation_plan = result.value
            self._validate_plan(state)
            await self._event(state, "plan", "completed", {"question": state.investigation_plan.question, "steps": [x.tool for x in state.investigation_plan.steps], "model": result.model})
        except Exception as exc:
            await self._fail(state, "plan", exc)
        return {"workflow": state}

    async def _retrieve(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        state.status = "investigating"
        raw, before = list(state.evidence), set(state.evidence_fingerprints)
        for step in state.investigation_plan.steps:
            if state.budget.tool_calls >= self.settings.max_tool_calls or state.budget.retrieved_items >= self.settings.max_retrieved_items:
                break
            fingerprint = hashlib.sha256(json.dumps(step.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()
            if fingerprint in state.query_fingerprints:
                continue
            state.query_fingerprints.add(fingerprint)
            state.budget.tool_calls += 1
            if step.tool == "get_customer":
                found = await self.customer_data.get_customer_evidence(state.ticket.customer_id)
            elif step.tool == "list_transactions":
                found = await self.customer_data.list_transaction_evidence(state.ticket.customer_id)
            elif step.tool == "list_refunds":
                found = await self.customer_data.list_refund_evidence(state.ticket.customer_id)
            else:
                found = await self.knowledge.search(str(step.arguments["query"]))
                if hasattr(self.knowledge, "last_cache_hit"):
                    state.budget.cache_hits += int(self.knowledge.last_cache_hit)
                    state.budget.cache_misses += int(not self.knowledge.last_cache_hit)
            found = found[: self.settings.max_retrieved_items - state.budget.retrieved_items]
            raw.extend(found)
            state.budget.retrieved_items += len(found)
            state.evidence_fingerprints.update(item.source_ref for item in found)
            await self._event(state, "retrieve", "tool_completed", {"tool": step.tool, "result_count": len(found), "evidence_refs": [item.source_ref for item in found]})
        state.new_evidence_count = len(state.evidence_fingerprints - before)
        state.evidence = self._bound(fuse_and_rerank(raw, state.investigation_plan.question, self.settings.max_reranked_items))
        state.budget.iterations += 1
        await self._event(state, "fuse_rerank", "completed", {"evidence_ids": [x.evidence_id for x in state.evidence], "new_evidence_count": state.new_evidence_count})
        return {"workflow": state}

    async def _draft(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        try:
            result = await self._model(state, "draft", lambda: self.model.draft(state.ticket, self._analysis(state), state.evidence))
            state.draft = result.value
            await self._event(state, "draft", "completed", {"claims": len(state.draft.claims), "proposed_action": state.draft.proposed_action.type, "model": result.model})
        except Exception as exc:
            await self._fail(state, "draft", exc)
        return {"workflow": state}

    async def _review(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        if state.errors:
            return {"workflow": state}
        try:
            result = await self._model(state, "review", lambda: self.model.review(state.ticket, state.draft, state.evidence))
            state.review = result.value
            issues = self._citation_issues(state)
            if issues:
                state.review.decision = "investigate" if state.budget.iterations < self.settings.max_iterations else "escalate"
                state.review.issues.extend(issues)
                state.review.checks["citations_valid"] = False
                state.review.next_investigation = state.review.next_investigation or "Find evidence supporting every draft claim."
            await self._event(state, "review", "completed", state.review.model_dump(mode="json") | {"model": result.model})
        except Exception as exc:
            await self._fail(state, "review", exc)
        return {"workflow": state}

    def _after_review(self, gs: GraphState) -> str:
        state = gs["workflow"]
        if state.errors or state.review.decision != "investigate":
            return "risk"
        exhausted = state.budget.iterations >= self.settings.max_iterations or state.budget.tool_calls >= self.settings.max_tool_calls or state.budget.model_calls >= self.settings.model_max_calls
        if exhausted or state.new_evidence_count == 0:
            self._escalate(state, "Investigation budget exhausted." if exhausted else "Investigation made no evidence progress.")
            return "risk"
        return "plan"

    async def _risk(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        if state.draft is None or state.review is None:
            self._escalate(state, state.errors[-1] if state.errors else "Workflow did not produce a reviewable draft.")
        action_issues = self._reconcile_action(state)
        if action_issues:
            self._escalate(state, "; ".join(action_issues))
        state.status = "risk_check"
        state.risk = assess_risk(state.draft.proposed_action, state.review, bool(state.ticket.customer_id), self.settings.max_action_amount_minor)
        await self._event(state, "risk", "route", state.risk.model_dump(mode="json"))
        return {"workflow": state}

    async def _act(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        action = state.draft.proposed_action if state.risk.decision == "execute" else ProposedAction(type="create_mock_escalation", parameters={"reason": state.risk.reasons, "ticket_id": state.ticket.ticket_id})
        key = hashlib.sha256(f"{state.ticket.ticket_id}:{json.dumps(action.model_dump(mode='json'), sort_keys=True)}".encode()).hexdigest()
        state.action_result = await self.actions.execute(state.run_id, action, key)
        state.status = "escalated" if state.action_result.status == "escalated" else "acted"
        await self._event(state, "act", "completed", state.action_result.model_dump(mode="json"))
        return {"workflow": state}

    async def _finalize(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        state.draft.customer_response = bounded_text(state.draft.customer_response, self.settings.max_response_characters)
        result = FinalResult(run_id=state.run_id, ticket_id=state.ticket.ticket_id, status=state.status, answer=state.draft.customer_response, evidence=state.evidence, review=state.review, risk=state.risk, action_result=state.action_result, budget=state.budget)
        await self.audit.finish_run(result)
        return {"workflow": state, "result": result}

    async def _model(self, state: WorkflowState, node: str, call: Callable[[], Awaitable[ModelResult[T]]]) -> ModelResult[T]:
        if state.budget.model_calls >= self.settings.model_max_calls:
            raise RuntimeError("Model call budget exhausted")
        result = await call()
        state.budget.model_calls += result.calls
        state.budget.output_tokens += result.output_tokens
        state.budget.cache_hits += int(result.cache_hit)
        state.budget.cache_misses += int(not result.cache_hit)
        if state.budget.model_calls > self.settings.model_max_calls:
            raise RuntimeError("Model call budget exceeded by structured-output repair")
        await self._event(state, node, "model_call", {"model": result.model, "calls": result.calls, "output_tokens": result.output_tokens, "cache_hit": result.cache_hit})
        return result

    def _validate_plan(self, state: WorkflowState) -> None:
        if not state.investigation_plan.steps:
            raise ValueError("Investigation plan contains no steps")
        for step in state.investigation_plan.steps:
            if step.tool in {"get_customer", "list_transactions", "list_refunds"}:
                step.arguments = {"customer_id": state.ticket.customer_id}
            elif not str(step.arguments.get("query", "")).strip():
                raise ValueError("knowledge_search requires a non-empty query")

    @staticmethod
    def _analysis(state: WorkflowState) -> ClassificationExtraction:
        return ClassificationExtraction(classification=state.classification, extraction=state.extraction)

    @staticmethod
    def _citation_issues(state: WorkflowState) -> list[str]:
        valid = {item.evidence_id for item in state.evidence}
        issues = []
        for claim in state.draft.claims:
            if not claim.evidence_ids:
                issues.append(f"Claim has no citations: {claim.text}")
            unknown = [x for x in claim.evidence_ids if x not in valid]
            if unknown:
                issues.append(f"Claim cites unknown evidence: {unknown}")
        return issues

    @staticmethod
    def _reconcile_action(state: WorkflowState) -> list[str]:
        """Bind consequential model parameters back to authoritative evidence."""
        action = state.draft.proposed_action
        if action.type != "record_mock_refund":
            return []
        transaction_id = str(action.parameters.get("transaction_id", ""))
        transactions = [item for item in state.evidence if item.source_ref == f"transactions/{transaction_id}" and item.metadata.get("status") == "settled"]
        if not transactions:
            return ["Proposed refund does not reference a cited settled transaction"]
        existing = [item for item in state.evidence if item.source_ref.startswith("refunds/") and item.metadata.get("status") in {"pending", "completed"}]
        if existing:
            return ["An existing refund is already pending or completed"]
        action.parameters["amount_minor"] = int(transactions[0].metadata["amount_minor"])
        action.parameters["currency"] = str(transactions[0].metadata.get("currency", ""))
        return []

    def _bound(self, evidence):
        remaining, bounded = self.settings.max_evidence_characters, []
        for item in evidence:
            if remaining <= 0:
                break
            item.content = bounded_text(item.content, remaining)
            remaining -= len(item.content)
            bounded.append(item)
        return bounded

    async def _fail(self, state: WorkflowState, node: str, exc: Exception) -> None:
        state.errors.append(f"{node} failed: {type(exc).__name__}: {exc}")
        self._escalate(state, "The model-backed workflow could not safely complete this ticket.")
        await self._event(state, node, "error", {"error_type": type(exc).__name__, "message": str(exc)})

    @staticmethod
    def _escalate(state: WorkflowState, reason: str) -> None:
        state.draft = ResolutionDraft(customer_response="We could not complete a sufficiently supported automated resolution. A support specialist should review this ticket.", internal_summary=reason, claims=[], proposed_action=ProposedAction(type="create_mock_escalation"), unresolved_questions=[reason], confidence=1)
        state.review = ReviewResult(decision="escalate", checks={"claims_supported": False, "citations_valid": False, "policy_compliant": True, "contradictions_resolved": False, "request_addressed": False}, issues=[reason], confidence=1)

    async def _event(self, state: WorkflowState, node: str, event_type: str, payload: dict) -> None:
        await self.audit.append_event(AuditEvent(run_id=state.run_id, node=node, event_type=event_type, payload=payload))
