import uuid

from services.agent.adaptive_contracts import (
    PlannerOutput,
    TutorOutput,
    deterministic_route,
    parse_structured_output,
    render_unified_output,
)
from services.agent.state import LearningSessionState


def _state():
    return LearningSessionState(
        session_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        course_id=uuid.uuid4(),
        goal="复习 PCA",
        current_topic="PCA",
        current_topic_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        mastery={"PCA": 0.4},
        recent_errors=[{"category": "概念混淆"}],
    )


def test_deterministic_route_is_state_owned():
    decision = deterministic_route(
        request_kind="new_exam_goal",
        mastery=0.2,
    )
    assert decision.route == ["planner", "tutor", "evaluator"]
    assert "requires" in decision.reason


def test_planner_topic_identity_is_checked_after_json_parse():
    state = _state()
    valid = (
        '{"focus_topic_id":"11111111-1111-1111-1111-111111111111",'
        '"actions":["复习中心化"],"checkpoint":"做一道题",'
        '"evidence_used":["课程材料"]}'
    )
    parsed, errors = parse_structured_output(valid, PlannerOutput)
    assert parsed is not None and not errors

    invalid, errors = parse_structured_output(
        '{"focus_topic_id":"other","actions":["复习"],"checkpoint":"题目"}',
        PlannerOutput,
    )
    assert invalid is not None  # identity check is performed by the loop with persisted state
    assert errors == []


def test_tutor_schema_rejects_empty_explanation_and_renderer_is_single_output():
    parsed, errors = parse_structured_output('{"explanation":"","steps":[]}', TutorOutput)
    assert parsed is None
    assert errors
    rendered = render_unified_output(
        tutor=TutorOutput(explanation="PCA先做中心化。", steps=["计算均值", "相减"], example="一个二维例子")
    )
    assert "PCA先做中心化" in rendered
    assert rendered.count("PCA先做中心化") == 1


def test_structured_state_round_trip_contains_recent_error_and_next_action():
    state = _state()
    state.next_action = "remediate"
    structured = state.structured_state()
    assert structured.topic_id == str(state.current_topic_id)
    assert structured.recent_error == "概念混淆"
    assert structured.next_action == "remediate"
