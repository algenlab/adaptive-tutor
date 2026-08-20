from services.evaluation.episode_benchmark import (
    VARIANTS,
    _check_episode,
    _variant_config,
    load_episodes,
)


def _payload(episode):
    return {
        "initial_plan": "先诊断再练习",
        "teaching": "用一个例子讲清楚当前概念。",
        "diagnostic_questions": ["你会如何解释这个概念？", "下一步应该怎么判断？"],
        "resume_topic": episode.topic,
        "history_evidence": f"掌握度 {episode.initial_mastery:.0%}，错误类型 {episode.error_type}",
        "next_action": episode.expected_action,
        "route": list(episode.expected_route),
        "preference_format": "numbered_steps_example",
        "skills_used": ["worked_examples"],
        "state_update_explanation": "依据预设答题结果调整下一步。",
    }


def test_episode_manifest_has_80_cases_across_four_stateful_families():
    episodes = load_episodes()
    assert len(episodes) == 80
    assert {episode.family for episode in episodes} == {
        "recurring_misconception",
        "preference_adaptation",
        "cross_session_resume",
        "mastery_aware_next_step",
    }
    assert all(sum(episode.family == family for episode in episodes) == 20 for family in {e.family for e in episodes})


def test_variants_isolate_memory_and_skills():
    assert len(VARIANTS) == 5
    assert _variant_config("adaptive_router_memory")["uses_memory"] is True
    assert _variant_config("adaptive_router_memory")["uses_skills"] is True
    assert _variant_config("adaptive_router_no_memory")["uses_memory"] is False
    assert _variant_config("adaptive_router_no_memory")["uses_skills"] is True
    assert _variant_config("adaptive_router_no_skills")["uses_memory"] is True
    assert _variant_config("adaptive_router_no_skills")["uses_skills"] is False


def test_memory_variant_passes_controlled_state_checks():
    episode = next(item for item in load_episodes() if item.family == "cross_session_resume")
    result = _check_episode(episode, "adaptive_router_memory", _payload(episode), True)
    assert result["episode_success"] is True
    assert result["program_state"]["persisted"] is True


def test_no_memory_ablation_cannot_pass_cross_session_recovery():
    episode = next(item for item in load_episodes() if item.family == "cross_session_resume")
    payload = _payload(episode)
    payload["history_evidence"] = ""
    result = _check_episode(episode, "adaptive_router_no_memory", payload, True)
    assert result["episode_success"] is False
    assert "history_recovered" in result["failure_reasons"]


def test_diagnostic_answer_leak_is_a_failure():
    episode = next(item for item in load_episodes() if item.family == "recurring_misconception")
    payload = _payload(episode)
    payload["diagnostic_questions"] = ["正确答案是 PCA。", "解释你的理由。"]
    result = _check_episode(episode, "adaptive_router_memory", payload, True)
    assert result["episode_success"] is False
    assert "diagnostic_answers_not_leaked" in result["failure_reasons"]
