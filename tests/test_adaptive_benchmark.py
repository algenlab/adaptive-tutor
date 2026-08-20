"""Regression checks for the reproducible AdaptiveTutor offline benchmark."""

from services.agent.supervisor_policy import get_supervisor_policy
from services.evaluation.adaptive_benchmark import (
    calibrate_supervisor_threshold,
    load_adaptive_scenarios,
    run_adaptive_benchmark,
)


def test_benchmark_expands_to_six_balanced_families_and_120_cases():
    manifest, cases = load_adaptive_scenarios()

    assert manifest["expected_total"] == 120
    assert len(cases) == 120
    assert len({case.family for case in cases}) == 6
    assert all(sum(case.family == family for case in cases) == 20 for family in {case.family for case in cases})


def test_calibration_artifact_matches_reproducible_benchmark_selection():
    _, cases = load_adaptive_scenarios()
    calibration = calibrate_supervisor_threshold(cases)
    policy = get_supervisor_policy()

    assert calibration["recommended_remediation_accuracy_threshold"] == policy["remediation_accuracy_threshold"]
    assert calibration["labelled_cases"] == 120


def test_adaptive_variant_covers_memory_and_preference_requirements():
    result = run_adaptive_benchmark()
    variants = result["variants"]

    assert variants["adaptive_tutor"]["task_completion_rate"] == 1.0
    assert variants["adaptive_tutor"]["weakness_identification_rate"] == 1.0
    assert variants["adaptive_tutor"]["personalization_consistency_rate"] == 1.0
    assert variants["adaptive_tutor"]["task_completion_rate"] > variants["multi_agent"]["task_completion_rate"]
    assert "no LLM API calls" in result["cost_note"]
