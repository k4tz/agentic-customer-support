from __future__ import annotations

from support_agent.domain.models import ProposedAction, ReviewResult, RiskDecision


def assess_risk(action: ProposedAction, review: ReviewResult, identity_verified: bool, max_amount_minor: int) -> RiskDecision:
    if not identity_verified and action.type in {"record_mock_refund", "add_mock_ticket_note"}:
        return RiskDecision(level="high", decision="escalate", reasons=["Customer identity is missing or unverified"], policy_rule_ids=["identity.required"], allowed_action="create_mock_escalation")
    if review.decision != "pass":
        return RiskDecision(level="high", decision="escalate", reasons=["Evidence review did not pass"], policy_rule_ids=["review.required"], allowed_action="create_mock_escalation")
    if action.type == "record_mock_refund":
        amount = int(action.parameters.get("amount_minor", 0))
        if amount > max_amount_minor:
            return RiskDecision(level="high", decision="escalate", reasons=["Refund exceeds the configured mock-action threshold"], policy_rule_ids=["refund.high_value"], allowed_action="create_mock_escalation")
    if action.type not in {"send_mock_response", "record_mock_refund", "add_mock_ticket_note"}:
        return RiskDecision(level="high", decision="escalate", reasons=["Action is not executable by the low-risk allowlist"], policy_rule_ids=["action.allowlist"], allowed_action="create_mock_escalation")
    return RiskDecision(level="low", decision="execute", reasons=["Review passed and action is allowlisted"], policy_rule_ids=["action.low_risk"], allowed_action=action.type)
