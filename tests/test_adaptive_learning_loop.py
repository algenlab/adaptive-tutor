"""Focused unit tests for Phase 1's bounded Supervisor learning loop."""

import uuid

from services.agent.agents.supervisor import SupervisorAgent
from services.agent.state import (
    LearningAction,
    LearningLoopStatus,
    LearningSessionState,
)


def _state(**overrides) -> LearningSessionState:
    defaults = {
        "session_id": uuid.uuid4(),
        "user_id": uuid.uuid4(),
        "course_id": uuid.uuid4(),
        "goal": "Prepare for the PCA and SVM exam",
    }
    defaults.update(overrides)
    return LearningSessionState(**defaults)


def test_session_state_round_trips_through_json_payload():
    state = _state(
        current_topic="PCA",
        mastery={"PCA": 0.35},
        assessment_problem_ids=[uuid.uuid4()],
        status=LearningLoopStatus.AWAITING_ASSESSMENT,
    )
    state.record("planner", "initial_plan_completed", tokens=120)

    restored = LearningSessionState.from_dict(state.to_dict())

    assert restored.session_id == state.session_id
    assert restored.assessment_problem_ids == state.assessment_problem_ids
    assert restored.mastery == {"PCA": 0.35}
    assert restored.trace[-1]["agent"] == "planner"


def test_supervisor_routes_initial_session_through_plan_teach_and_evaluate():
    supervisor = SupervisorAgent()
    state = _state()

    assert supervisor.decide(state).next_action == LearningAction.PLANNER
    state.status = LearningLoopStatus.PLANNED
    assert supervisor.decide(state).next_action == LearningAction.TUTOR
    state.status = LearningLoopStatus.TAUGHT
    decision = supervisor.decide(state)
    assert decision.next_action == LearningAction.EVALUATOR
    assert decision.mode == "create_assessment"


def test_supervisor_remediates_low_accuracy_once_then_replans():
    supervisor = SupervisorAgent()
    state = _state(
        status=LearningLoopStatus.EVALUATED,
        assessment_result={"accuracy": 1 / 3},
    )

    decision = supervisor.decide(state)
    assert decision.next_action == LearningAction.TUTOR
    assert decision.mode == "remediate"

    state.remediation_attempts = 1
    assert supervisor.decide(state).next_action == LearningAction.PLANNER


def test_supervisor_replans_after_strong_diagnostic_then_completes():
    supervisor = SupervisorAgent()
    state = _state(
        status=LearningLoopStatus.EVALUATED,
        assessment_result={"accuracy": 1.0},
    )

    assert supervisor.decide(state).next_action == LearningAction.PLANNER
    state.status = LearningLoopStatus.REPLANNED
    assert supervisor.decide(state).next_action == LearningAction.COMPLETE
