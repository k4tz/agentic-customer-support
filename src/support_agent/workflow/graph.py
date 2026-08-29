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
    OUT_OF_SCOPE_RESPONSE = "I can only help with customer-support requests about billing, subscriptions, accounts, or technical issues. That request is outside the permitted scope."

    def __init__(self, settings: Settings, customer_data: CustomerDataRepository, knowledge: KnowledgeRepository, model: ModelGateway, actions: ActionGateway, audit: AuditRepository):
        self.settings, self.customer_data, self.knowledge = settings, customer_data, knowledge
        self.model, self.actions, self.audit = model, actions, audit
        self._progress_sinks: dict[str, Callable[[dict], Awaitable[None]]] = {}
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(GraphState)
        nodes = {"intake": self._intake, "classify_extract": self._classify, "conversational": self._conversational, "out_of_scope": self._out_of_scope, "missing_information": self._missing_information, "plan": self._plan, "retrieve": self._retrieve, "draft": self._draft, "review": self._review, "risk": self._risk, "act": self._act, "finalize": self._finalize}
        for name, node in nodes.items():
            builder.add_node(name, node)
        builder.add_edge(START, "intake")
        builder.add_edge("intake", "classify_extract")
        builder.add_conditional_edges("classify_extract", self._after_classify, {"conversational": "conversational", "out_of_scope": "out_of_scope", "missing_information": "missing_information", "plan": "plan", "risk": "risk"})
        builder.add_edge("conversational", "risk")
        builder.add_edge("out_of_scope", "risk")
        builder.add_edge("missing_information", "risk")
        builder.add_conditional_edges("plan", lambda s: "risk" if s["workflow"].errors else "retrieve", {"retrieve": "retrieve", "risk": "risk"})
        builder.add_edge("retrieve", "draft")
        builder.add_edge("draft", "review")
        builder.add_conditional_edges("review", self._after_review, {"plan": "plan", "risk": "risk"})
        builder.add_edge("risk", "act")
        builder.add_edge("act", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=InMemorySaver())

    async def run(self, ticket: TicketInput, progress: Callable[[dict], Awaitable[None]] | None = None) -> FinalResult:
        if len(ticket.subject) + len(ticket.message) > self.settings.max_ticket_characters:
            raise ValueError(f"Ticket content exceeds MAX_TICKET_CHARACTERS={self.settings.max_ticket_characters}")
        state = WorkflowState(run_id=f"run_{uuid4().hex}", ticket=ticket)
        if progress is not None:
            self._progress_sinks[state.run_id] = progress
        budgets = {"iterations": self.settings.max_iterations, "tool_calls": self.settings.max_tool_calls, "retrieved_items": self.settings.max_retrieved_items, "model_calls": self.settings.model_max_calls}
        await self.audit.create_run(state.run_id, ticket.ticket_id, budgets)
        try:
            output = await self.graph.ainvoke(
                {"workflow": state, "result": None},
                {
                    "configurable": {"thread_id": state.run_id},
                    "recursion_limit": self.settings.graph_recursion_limit,
                    "run_name": "customer-support-investigation",
                    "tags": ["customer-support", "workflow-v1"],
                    "metadata": {"run_id": state.run_id, "ticket_id": state.ticket.ticket_id, "model_provider": self.settings.model_provider},
                },
            )
            return output["result"]
        finally:
            self._progress_sinks.pop(state.run_id, None)

    async def _intake(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._progress(state, "accepted", "Your message has been received.")
        await self._event(state, "intake", "completed", {"customer_id_present": bool(state.ticket.customer_id), "output_controls": model_call_policy(self.settings).model_dump(mode="json")})
        return {"workflow": state}

    async def _classify(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._progress(state, "classifying", "Understanding your request.")
        try:
            result = await self._model(state, "classify_extract", lambda: self.model.classify_extract(state.ticket))
            state.classification_result = result.value
            state.classification, state.extraction = result.value.classification, result.value.extraction
            if not state.ticket.customer_id and "customer_id" not in state.extraction.required_missing_fields:
                if result.value.route == "investigation_required":
                    state.extraction.required_missing_fields.append("customer_id")
                    result.value.route = "missing_information"
                    result.value.direct_response = "Please provide your customer ID so I can investigate this request safely."
            if result.value.route in {"conversational", "missing_information"} and not result.value.direct_response:
                raise ValueError(f"{result.value.route} classification requires direct_response")
            if result.value.route == "out_of_scope":
                result.value.direct_response = None
                result.value.classification.category = "out_of_scope"
            if result.value.route == "missing_information" and not state.extraction.required_missing_fields:
                raise ValueError("missing_information classification requires required_missing_fields")
            await self._event(state, "classify_extract", "completed", {"route": result.value.route, "category": state.classification.category, "intent": state.extraction.intent, "model": result.model})
        except Exception as exc:
            await self._fail(state, "classify_extract", exc)
        return {"workflow": state}

    @staticmethod
    def _after_classify(gs: GraphState) -> str:
        state = gs["workflow"]
        if state.errors:
            return "risk"
        route = state.classification_result.route if state.classification_result is not None else None
        if route is None:
            route = "missing_information" if state.extraction.required_missing_fields else "plan"
        return {"investigation_required": "plan"}.get(route, route)

    async def _conversational(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._progress(state, "responding", "Preparing a response.")
        self._direct_response(state, state.classification_result.direct_response, "Conversational request answered without investigation.")
        await self._event(state, "conversational", "completed", {"route": "conversational"})
        return {"workflow": state}

    async def _out_of_scope(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._progress(state, "declining", "This request is outside the permitted support scope.")
        self._direct_response(state, self.OUT_OF_SCOPE_RESPONSE, "Request declined by the support-scope guardrail.")
        await self._event(state, "out_of_scope", "completed", {"route": "out_of_scope", "response_source": "application_constant"})
        return {"workflow": state}

    async def _missing_information(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._progress(state, "needs_information", "A little more information is needed before investigation.")
        self._direct_response(state, state.classification_result.direct_response, f"Missing required fields: {state.extraction.required_missing_fields}")
        await self._event(state, "review", "completed", state.review.model_dump(mode="json"))
        return {"workflow": state}

    async def _plan(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._progress(state, "planning", "Planning the investigation.")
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
        await self._progress(state, "retrieving", "Checking account records and support guidance.")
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
            elif step.tool == "get_active_subscription":
                found = await self.customer_data.get_subscription_evidence(state.ticket.customer_id)
            elif step.tool == "list_transactions":
                found = await self.customer_data.list_transaction_evidence(state.ticket.customer_id)
            elif step.tool == "list_refunds":
                found = await self.customer_data.list_refund_evidence(state.ticket.customer_id)
            elif step.tool == "list_recent_tickets":
                found = await self.customer_data.list_ticket_evidence(state.ticket.customer_id)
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
        await self._progress(state, "drafting", "Preparing an evidence-backed response.")
        try:
            result = await self._model(state, "draft", lambda: self.model.draft(state.ticket, self._analysis(state), state.evidence))
            state.draft = result.value
            await self._event(state, "draft", "completed", {"claims": len(state.draft.claims), "proposed_action": state.draft.proposed_action.type, "action_parameters": state.draft.proposed_action.parameters, "model": result.model})
        except Exception as exc:
            await self._fail(state, "draft", exc)
        return {"workflow": state}

    async def _review(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        await self._progress(state, "reviewing", "Reviewing the response for accuracy and policy compliance.")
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
        await self._progress(state, "assessing_risk", "Checking whether the proposed outcome is safe.")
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
        await self._progress(state, "finalizing", "Finalizing the outcome.")
        action = state.draft.proposed_action if state.risk.decision == "execute" else ProposedAction(type="create_mock_escalation", parameters={"reason": state.risk.reasons, "ticket_id": state.ticket.ticket_id})
        key = hashlib.sha256(f"{state.ticket.ticket_id}:{json.dumps(action.model_dump(mode='json'), sort_keys=True)}".encode()).hexdigest()
        state.action_result = await self.actions.execute(state.run_id, action, key)
        state.status = "escalated" if state.action_result.status == "escalated" else "acted"
        if state.action_result.status == "escalated" and state.action_result.mock:
            state.draft.customer_response = "[Mock escalation] This request is beyond what the automated assistant can safely resolve. In an integrated application, a support ticket would be created and the support team would continue the conversation with you over email."
        await self._event(state, "act", "completed", state.action_result.model_dump(mode="json"))
        return {"workflow": state}

    async def _finalize(self, gs: GraphState) -> dict:
        state = gs["workflow"]
        state.draft.customer_response = bounded_text(state.draft.customer_response, self.settings.max_response_characters)
        result = FinalResult(run_id=state.run_id, ticket_id=state.ticket.ticket_id, route=state.classification_result.route if state.classification_result else None, classification=state.classification, status=state.status, answer=state.draft.customer_response, evidence=state.evidence, review=state.review, risk=state.risk, action_result=state.action_result, budget=state.budget)
        await self.audit.finish_run(result)
        await self._progress(state, "completed", "Your request has been processed.")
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
            if step.tool in {"get_customer", "get_active_subscription", "list_transactions", "list_refunds", "list_recent_tickets"}:
                step.arguments = {"customer_id": state.ticket.customer_id}
            elif not str(step.arguments.get("query", "")).strip():
                raise ValueError("knowledge_search requires a non-empty query")

    @staticmethod
    def _analysis(state: WorkflowState) -> ClassificationExtraction:
        return state.classification_result

    @staticmethod
    def _citation_issues(state: WorkflowState) -> list[str]:
        valid = {item.evidence_id for item in state.evidence}
        canonical = {}
        for evidence_id in valid:
            key = "".join(character for character in evidence_id.lower() if character.isalnum())
            canonical.setdefault(key, []).append(evidence_id)
        issues = []
        for claim in state.draft.claims:
            if not claim.evidence_ids:
                issues.append(f"Claim has no citations: {claim.text}")
            reconciled = []
            unknown = []
            for evidence_id in claim.evidence_ids:
                if evidence_id in valid:
                    reconciled.append(evidence_id)
                    continue
                matches = canonical.get("".join(character for character in evidence_id.lower() if character.isalnum()), [])
                if len(matches) == 1:
                    reconciled.append(matches[0])
                else:
                    unknown.append(evidence_id)
            claim.evidence_ids = reconciled + unknown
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
        transaction_id = transaction_id.removeprefix("transactions/").removeprefix("ev_txn_")
        settled = [item for item in state.evidence if item.source_ref.startswith("transactions/") and item.metadata.get("status") == "settled"]
        transactions = [item for item in settled if item.source_ref == f"transactions/{transaction_id}"]
        if not transactions and not transaction_id:
            groups = {}
            for item in settled:
                key = (item.metadata.get("amount_minor"), item.metadata.get("currency"), item.metadata.get("external_ref"))
                groups.setdefault(key, []).append(item)
            duplicate_groups = [items for items in groups.values() if len(items) >= 2]
            if len(duplicate_groups) == 1:
                transactions = [max(duplicate_groups[0], key=lambda item: item.occurred_at)]
                transaction_id = str(transactions[0].metadata["transaction_id"])
        if not transactions:
            return ["Proposed refund does not reference a cited settled transaction"]
        existing = [item for item in state.evidence if item.source_ref.startswith("refunds/") and item.metadata.get("status") in {"pending", "completed"}]
        if existing:
            return ["An existing refund is already pending or completed"]
        action.parameters["amount_minor"] = int(transactions[0].metadata["amount_minor"])
        action.parameters["currency"] = str(transactions[0].metadata.get("currency", ""))
        action.parameters["transaction_id"] = transaction_id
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

    @staticmethod
    def _direct_response(state: WorkflowState, response: str, summary: str) -> None:
        state.draft = ResolutionDraft(customer_response=response, internal_summary=summary, claims=[], proposed_action=ProposedAction(type="send_mock_response"), confidence=1)
        state.review = ReviewResult(decision="pass", checks={"claims_supported": True, "citations_valid": True, "policy_compliant": True, "contradictions_resolved": True, "request_addressed": True}, confidence=1)

    async def _progress(self, state: WorkflowState, stage: str, message: str) -> None:
        sink = self._progress_sinks.get(state.run_id)
        if sink is not None:
            try:
                await sink({"run_id": state.run_id, "stage": stage, "message": message})
            except Exception:
                pass

    async def _event(self, state: WorkflowState, node: str, event_type: str, payload: dict) -> None:
        await self.audit.append_event(AuditEvent(run_id=state.run_id, node=node, event_type=event_type, payload=payload))
