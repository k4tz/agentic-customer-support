from support_agent.domain.models import ProposedAction


def test_proposed_action_accepts_model_action_type_alias():
    action = ProposedAction.model_validate({"action_type": "send_mock_response", "parameters": {}})

    assert action.type == "send_mock_response"
    assert action.model_dump() == {"type": "send_mock_response", "parameters": {}}
