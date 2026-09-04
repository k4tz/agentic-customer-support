from __future__ import annotations

import json
from pathlib import Path

from support_agent.domain.models import ActionResult, BudgetUsage, FinalResult, ReviewResult, RiskDecision, TicketClassification
from support_agent.services.evaluation import score_case


def test_evaluation_dataset_is_substantial_and_well_formed():
    cases = [json.loads(line) for line in Path("evals/cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases) >= 20
    assert len({case["case_id"] for case in cases}) == len(cases)
    assert {case["expected_route"] for case in cases} == {"conversational", "investigation_required", "missing_information", "out_of_scope"}
    assert all("ticket" in case and "expected_action" in case and "expected_risk" in case for case in cases)


def test_evaluation_scoring_checks_route_action_risk_and_evidence():
    case = {"case_id": "x", "expected_route": "conversational", "expected_action": "send_mock_response", "expected_risk": "low", "required_evidence": [], "forbidden_claims": ["refund issued"]}
    checks = {"claims_supported": True, "citations_valid": True, "policy_compliant": True, "contradictions_resolved": True, "request_addressed": True}
    result = FinalResult(run_id="r", ticket_id="t", route="conversational", classification=TicketClassification(category="general", subcategory="greeting", confidence=1), status="acted", answer="Hello", evidence=[], review=ReviewResult(decision="pass", checks=checks, confidence=1), risk=RiskDecision(level="low", decision="execute", reasons=[], policy_rule_ids=[], allowed_action="send_mock_response"), action_result=ActionResult(action_id="a", action_type="send_mock_response", status="completed"), budget=BudgetUsage())
    assert score_case(case, result)["passed"] is True
