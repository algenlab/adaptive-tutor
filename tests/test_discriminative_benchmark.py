from collections import Counter

from services.evaluation.discriminative_benchmark import HARD_EPISODES, score_episode
from services.evaluation.fixture_llm import ProtocolFixtureLLMClient


def test_hard_manifest_has_three_cards_per_family():
    assert len(HARD_EPISODES) == 12
    assert Counter(item.family for item in HARD_EPISODES) == {
        "memory_conflict": 3,
        "strategy_switch": 3,
        "cross_session_distractor": 3,
        "fault_recovery": 3,
    }


def _passing_observation(episode):
    observation = {
        "recovered_topic": episode.topic,
        "used_error": episode.relevant_error,
        "evidence_refs": [episode.required_evidence],
        "strategy_sequence": list(episode.expected_strategies),
        "route_sequence": list(episode.expected_routes),
        "mastery_sequence": [0.30, 0.45, 0.70],
        "diagnostic_questions": [f"Explain the distinction in {episode.topic}."],
        "final_answer": f"{episode.topic}: " + "grounded explanation and counterexample " * 8,
        "state_integrity": True,
        "assessment_state_recovered": True,
        "recovered_fault": episode.injected_fault,
        "retry_count": 1,
    }
    return observation


def test_shared_scorer_accepts_complete_outcomes_for_both_architectures():
    for episode in HARD_EPISODES:
        result = score_episode(episode, _passing_observation(episode))
        assert result["passed"], (episode.task_id, result)


def test_shared_scorer_rejects_empty_or_semantically_wrong_outputs():
    episode = HARD_EPISODES[0]
    observation = _passing_observation(episode)
    observation.update({
        "recovered_topic": episode.distractor_topic,
        "used_error": episode.stale_error,
        "final_answer": "完成",
        "diagnostic_questions": ["The correct answer is PCA. Explain why."],
    })
    result = score_episode(episode, observation)
    assert not result["passed"]
    assert not result["checks"]["topic_recovered"]
    assert not result["checks"]["relevant_error_used"]
    assert not result["checks"]["stale_error_ignored"]
    assert not result["checks"]["meaningful_final_answer"]
    assert not result["checks"]["diagnostic_no_answer_leak"]


def test_protocol_fixture_returns_valid_planner_and_quiz_json():
    import asyncio
    import json

    async def run():
        client = ProtocolFixtureLLMClient()
        planner, _ = await client.chat(
            "Study Planner",
            "Persisted topic_id (must not change): 11111111-1111-1111-1111-111111111111\n"
            "Return JSON only with keys: focus_topic_id, objectives, checkpoint, evidence_refs, plan_markdown.",
        )
        quiz, _ = await client.chat(
            "You are an expert educator creating practice questions from learning materials.",
            "## PCA\nPCA finds a maximum-variance projection.",
        )
        return planner, quiz

    planner, quiz = asyncio.run(run())
    assert json.loads(planner)["focus_topic_id"] == "11111111-1111-1111-1111-111111111111"
    assert json.loads(quiz)[0]["question_type"] == "short_answer"
