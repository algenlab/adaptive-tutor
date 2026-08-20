from services.evaluation.strong_benchmark import STRONG_EPISODES, score_episode
from services.evaluation.strong_episode_worker import _adaptive_action


def test_strong_manifest_is_frozen_and_balanced():
    assert len(STRONG_EPISODES) == 24
    assert len({item.task_id for item in STRONG_EPISODES}) == 24
    assert {family: sum(item.family == family for item in STRONG_EPISODES) for family in {
        "answer_routing", "memory_resolution", "cross_session", "rag_recovery",
    }} == {
        "answer_routing": 6, "memory_resolution": 6,
        "cross_session": 6, "rag_recovery": 6,
    }


def test_adaptive_route_uses_bounded_next_action_not_free_form_mode():
    row = {"artifacts": {"trace": [
        {"event": "assessment_evaluated"},
        {"event": "decision", "next_action": "tutor", "mode": "interactive"},
        {"event": "decision", "next_action": "planner", "mode": "replan"},
    ]}}
    assert _adaptive_action(row) == "remediate"


def test_answer_routing_score_requires_persisted_answer_and_route():
    episode = next(item for item in STRONG_EPISODES if item.task_id == "answer_routing-01")
    observation = {
        "execution_complete": True,
        "topic": episode.topic,
        "final_answer": (
            f"The learner {episode.relevant_error}. "
            "This explanation directly addresses the current misconception with a worked example "
            "and keeps unrelated course topics out of the response. " * 2
        ),
        "diagnostic_questions": ["Explain the distinction in your own words."],
        "verified_course_source": True,
        "state_integrity": True,
        "action": episode.expected_action,
        "mastery_direction_correct": True,
        "real_answer_persisted": True,
    }
    assert score_episode(episode, observation)["passed"] is True
    observation["real_answer_persisted"] = False
    assert score_episode(episode, observation)["passed"] is False
