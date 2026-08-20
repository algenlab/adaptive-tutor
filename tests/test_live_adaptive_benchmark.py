"""Pure-contract tests for the provider-backed AdaptiveTutor benchmark."""

from services.evaluation.live_adaptive_benchmark import (
    VARIANTS,
    _aggregate,
    _learner_profile,
    _to_live_case,
    load_live_cases,
)
from services.evaluation.adaptive_benchmark import AdaptiveScenario


def test_live_cases_reuse_the_exact_v1_120_case_manifest():
    cases = load_live_cases()
    assert len(cases) == 120
    assert {case.family for case in cases} == {
        "single_turn_explanation", "exam_learning_loop", "recurring_misconception",
        "preference_adaptation", "cross_session_resume", "mastery_aware_next_step",
    }
    assert len({case.family for case in load_live_cases(limit=6, stratified=True)}) == 6


def test_profile_fixture_only_claims_history_when_the_case_requires_memory():
    no_memory = _to_live_case(AdaptiveScenario(
        case_id="one", family="single_turn_explanation", message="explain x", topic="X",
        required_agents=("tutor",), requires_memory=False, requires_preference=False,
        expects_weakness_identification=False, expected_remediation=None, assessment_accuracy=None,
    ))
    with_memory = _to_live_case(AdaptiveScenario(
        case_id="two", family="recurring_misconception", message="continue", topic="Y",
        required_agents=("tutor",), requires_memory=True, requires_preference=True,
        expects_weakness_identification=True, expected_remediation=True, assessment_accuracy=0.33,
    ))
    assert "No reliable prior error" in _learner_profile(no_memory)
    assert "35%" in _learner_profile(with_memory)
    assert "Confirmed preference" in _learner_profile(with_memory)


def test_aggregate_reports_actual_usage_and_pass_rate_without_relabeling_it_as_learning_gain():
    result = {
        "case": {"family": "exam_learning_loop"},
        "variants": {
            variant: {
                "judge": {"passed": variant == "adaptive_tutor", "score": 4 if variant == "adaptive_tutor" else 3, "missing": []},
                "usage": {"input_tokens": 10, "output_tokens": 5, "model_calls": 2, "latency_ms_sum": 30},
            }
            for variant in VARIANTS
        },
    }
    summary = _aggregate([result])
    assert summary["variants"]["adaptive_tutor"]["rubric_pass_rate"] == 1.0
    assert summary["variants"]["single_agent"]["actual_total_tokens"] == 15
    assert summary["families"]["exam_learning_loop"]["multi_agent_stateless"]["actual_model_calls"] == 2
