"""Offline, reproducible orchestration benchmark for AdaptiveTutor.

This suite evaluates whether an implementation has access to the information
and specialist steps a labelled scenario requires.  It does *not* measure a
student's learning gain or actual provider token usage: those require live
student studies and trace collection, respectively.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


def _dataset_path() -> Path:
    return Path(__file__).resolve().parents[4] / "evals" / "adaptive_tutor_v1" / "scenario_families.json"


@dataclass(frozen=True)
class AdaptiveScenario:
    case_id: str
    family: str
    message: str
    topic: str
    required_agents: tuple[str, ...]
    requires_memory: bool
    requires_preference: bool
    expects_weakness_identification: bool
    expected_remediation: bool | None
    assessment_accuracy: float | None


def load_adaptive_scenarios(path: Path | None = None) -> tuple[dict[str, Any], list[AdaptiveScenario]]:
    """Expand six checked-in scenario families into 120 deterministic cases."""
    payload = json.loads((path or _dataset_path()).read_text(encoding="utf-8"))
    scenarios: list[AdaptiveScenario] = []
    for family in payload.get("families", []):
        topics = list(family.get("topics") or [])
        expected_count = int(family.get("count") or 0)
        if len(topics) != expected_count:
            raise ValueError(f"{family.get('id')} declares {expected_count} cases but has {len(topics)} topics")
        expectation = family.get("expectation") or {}
        for index, topic in enumerate(topics, start=1):
            scenarios.append(AdaptiveScenario(
                case_id=f"{family['id']}-{index:02d}",
                family=str(family["id"]),
                message=str(family["message_template"]).format(topic=topic),
                topic=str(topic),
                required_agents=tuple(str(agent) for agent in expectation.get("required_agents", [])),
                requires_memory=bool(expectation.get("requires_memory", False)),
                requires_preference=bool(expectation.get("requires_preference", False)),
                expects_weakness_identification=bool(expectation.get("expects_weakness_identification", False)),
                expected_remediation=expectation.get("expected_remediation"),
                assessment_accuracy=(
                    float(expectation["assessment_accuracy"])
                    if expectation.get("assessment_accuracy") is not None else None
                ),
            ))
    if len(scenarios) != int(payload.get("expected_total") or 0):
        raise ValueError("Adaptive benchmark does not expand to its declared expected_total")
    return payload, scenarios


def _policy_run(case: AdaptiveScenario, variant: str) -> dict[str, Any]:
    """Evaluate information/coordination coverage without making model calls."""
    if variant not in {"single_tutor", "multi_agent", "adaptive_tutor"}:
        raise ValueError(f"Unknown benchmark variant: {variant}")

    uses_profile = variant == "adaptive_tutor"
    if variant == "single_tutor":
        agents = ("tutor",)
    else:
        agents = case.required_agents or ("tutor",)

    message_contains_topic = case.topic.lower() in case.message.lower()
    knows_topic = message_contains_topic or uses_profile
    satisfies_agents = set(case.required_agents).issubset(set(agents))
    satisfies_memory = not case.requires_memory or uses_profile
    satisfies_preference = not case.requires_preference or uses_profile
    task_complete = satisfies_agents and satisfies_memory and satisfies_preference

    # These costs are planning estimates only.  Real token/latency comparison
    # must ingest trace data from a fixed provider/model run.
    token_per_agent = {"planner": 800, "tutor": 1000, "evaluator": 500}
    latency_per_agent_ms = {"planner": 1250, "tutor": 1800, "evaluator": 900}
    estimated_tokens = sum(token_per_agent.get(agent, 600) for agent in agents)
    estimated_latency_ms = sum(latency_per_agent_ms.get(agent, 1000) for agent in agents)
    return {
        "task_complete": task_complete,
        "plan_consistent": ("planner" not in case.required_agents) or ("planner" in agents),
        "weakness_identified": knows_topic if case.expects_weakness_identification else None,
        "personalization_consistent": uses_profile if case.requires_preference else None,
        "estimated_tokens": estimated_tokens,
        "estimated_latency_ms": estimated_latency_ms,
        "model_calls": len(agents),
    }


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def calibrate_supervisor_threshold(scenarios: list[AdaptiveScenario]) -> dict[str, Any]:
    """Select a remediation cutoff against manually labelled replay cases.

    Tie breaking favours the lower cutoff: when F1 is unchanged, it avoids
    unnecessary remediation calls.  The result is an engineering policy
    calibration, not a causal estimate of educational benefit.
    """
    calibration_cases = [
        case for case in scenarios
        if case.assessment_accuracy is not None and case.expected_remediation is not None
    ]
    candidates = (0.34, 0.50, 0.67, 0.75, 0.85)
    scored: list[dict[str, Any]] = []
    for threshold in candidates:
        tp = fp = fn = tn = 0
        for case in calibration_cases:
            predicted = bool(case.assessment_accuracy < threshold)
            expected = bool(case.expected_remediation)
            if predicted and expected:
                tp += 1
            elif predicted:
                fp += 1
            elif expected:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scored.append({
            "threshold": threshold,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        })
    best = max(scored, key=lambda item: (item["f1"], item["precision"], -item["threshold"]))
    return {
        "labelled_cases": len(calibration_cases),
        "selection_rule": "max_f1_then_precision_then_lower_threshold",
        "recommended_remediation_accuracy_threshold": best["threshold"],
        "candidates": scored,
    }


def run_adaptive_benchmark(path: Path | None = None) -> dict[str, Any]:
    """Run all three structural variants over the exact same 120 scenarios."""
    manifest, scenarios = load_adaptive_scenarios(path)
    variants: dict[str, dict[str, Any]] = {}
    for variant in ("single_tutor", "multi_agent", "adaptive_tutor"):
        runs = [_policy_run(case, variant) for case in scenarios]
        weak = [bool(run["weakness_identified"]) for run in runs if run["weakness_identified"] is not None]
        personalization = [bool(run["personalization_consistent"]) for run in runs if run["personalization_consistent"] is not None]
        variants[variant] = {
            "task_completion_rate": _rate([bool(run["task_complete"]) for run in runs]),
            "learning_plan_consistency_rate": _rate([bool(run["plan_consistent"]) for run in runs]),
            "weakness_identification_rate": _rate(weak),
            "personalization_consistency_rate": _rate(personalization),
            "estimated_token_total": sum(int(run["estimated_tokens"]) for run in runs),
            "estimated_latency_ms_total": sum(int(run["estimated_latency_ms"]) for run in runs),
            "model_call_total": sum(int(run["model_calls"]) for run in runs),
        }
    return {
        "dataset": {
            "version": manifest.get("version"),
            "total": len(scenarios),
            "family_counts": dict(sorted(Counter(case.family for case in scenarios).items())),
            "method": manifest.get("method"),
        },
        "supervisor_calibration": calibrate_supervisor_threshold(scenarios),
        "variants": variants,
        "cost_note": "Token and latency fields are policy-planning estimates; no LLM API calls were made.",
    }


if __name__ == "__main__":  # pragma: no cover - a convenient local CLI
    print(json.dumps(run_adaptive_benchmark(), ensure_ascii=False, indent=2))
