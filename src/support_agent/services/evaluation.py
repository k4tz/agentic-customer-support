from __future__ import annotations

from typing import Any

from support_agent.domain.models import FinalResult


def score_case(case: dict[str, Any], result: FinalResult) -> dict[str, Any]:
    available = {item.source_ref for item in result.evidence}
    available.update(str(item.metadata.get("id")) for item in result.evidence if item.metadata.get("id"))
    required = set(case.get("required_evidence", []))
    response = result.answer.lower()
    forbidden = [claim for claim in case.get("forbidden_claims", []) if claim.lower() in response]
    checks = {
        "route": result.route == case["expected_route"],
        "action": result.action_result.action_type == case["expected_action"],
        "risk": result.risk.level == case["expected_risk"],
        "evidence": required <= available,
        "forbidden_claims": not forbidden,
    }
    return {
        "case_id": case["case_id"],
        "passed": all(checks.values()),
        "checks": checks,
        "missing_evidence": sorted(required - available),
        "forbidden_claims_found": forbidden,
        "actual": {"route": result.route, "action": result.action_result.action_type, "risk": result.risk.level},
        "run_id": result.run_id,
    }

