from support_agent.domain.models import ProposedAction, ReviewResult
from support_agent.services.risk_policy import assess_risk


def passing_review():
    return ReviewResult(decision="pass", checks={"claims_supported": True, "citations_valid": True, "policy_compliant": True, "contradictions_resolved": True, "request_addressed": True}, confidence=1)


def test_high_value_refund_cannot_be_lowered():
    risk = assess_risk(ProposedAction(type="record_mock_refund", parameters={"amount_minor": 5001}), passing_review(), True, 5000)
    assert risk.level == "high"
    assert risk.decision == "escalate"


def test_low_value_mock_refund_can_execute():
    risk = assess_risk(ProposedAction(type="record_mock_refund", parameters={"amount_minor": 1999}), passing_review(), True, 5000)
    assert risk.level == "low"
    assert risk.decision == "execute"
