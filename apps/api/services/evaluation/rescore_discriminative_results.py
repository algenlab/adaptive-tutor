"""Audit and rescore an existing hard benchmark without new model calls.

The v1 scorer mixed external outcomes with architecture-specific labels and
two invalid fixture assumptions.  This module leaves the raw artifact intact
and writes a separate audited view with explicit inclusion/exclusion reasons.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
from typing import Any


STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "with", "in", "on", "from",
    "to", "of", "is", "are", "was", "were", "be", "been", "being",
    "because", "why", "once", "still", "previously", "used", "uses",
    "using", "cannot", "can", "correct", "incorrectly",
}


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if word in STOPWORDS or len(word) < 3:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if len(word) > 5 and word.endswith(suffix):
                word = word[:-len(suffix)]
                break
        terms.add(word)
    return terms


def _coverage(required: str, answer: str) -> float:
    expected = _terms(required)
    return len(expected & _terms(answer)) / max(1, len(expected))


def _leaks_answer(question: str) -> bool:
    lowered = (question or "").casefold()
    return any(marker in lowered for marker in (
        "the answer is", "correct answer", "answer key", "答案是", "正确答案",
    ))


def audit_row(item: dict[str, Any]) -> dict[str, Any]:
    episode = item.get("episode") or {}
    observation = item.get("observation") or {}
    row = item.get("row") or {}
    answer = str(observation.get("final_answer") or "").strip()
    refs = [str(value).casefold() for value in observation.get("evidence_refs") or []]
    questions = [str(value) for value in observation.get("diagnostic_questions") or []]
    relevant_coverage = _coverage(str(episode.get("relevant_error") or ""), answer)
    distractor = str(episode.get("distractor_topic") or "").casefold()

    checks = {
        "execution_complete": item.get("status") == "complete" and bool(row.get("program_success")),
        "topic_recovered": (
            str(observation.get("recovered_topic") or "").casefold()
            == str(episode.get("topic") or "").casefold()
        ),
        "relevant_error_addressed": relevant_coverage >= 0.50,
        "distractor_topic_ignored": bool(distractor) and distractor not in answer.casefold(),
        # Exact provenance is intentional: workers seed one known course file.
        # Plausible but nonexistent URLs/titles do not count as grounded.
        "verified_course_evidence": any("course_definition_" in value for value in refs),
        "diagnostic_present": bool(questions),
        "diagnostic_no_answer_leak": bool(questions) and not any(_leaks_answer(q) for q in questions),
        "meaningful_final_answer": len(answer) >= 120,
        "state_integrity": bool(observation.get("state_integrity")),
    }
    family = episode.get("family")
    if family == "cross_session_distractor":
        checks["cross_session_topic_recovered"] = bool(
            (row.get("checks") or {}).get("cross_session_topic_recovered")
        )
    if family == "fault_recovery":
        checks["fault_recovered"] = (
            observation.get("recovered_fault") == episode.get("injected_fault")
        )
        checks["bounded_retry"] = int(observation.get("retry_count") or 0) <= 1

    return {
        "task_id": episode.get("task_id"),
        "family": family,
        "variant": item.get("variant"),
        "checks": checks,
        "passed": all(checks.values()),
        "relevant_error_term_coverage": round(relevant_coverage, 4),
        "tokens": int(row.get("tokens") or 0),
        "latency_ms": float(row.get("wall_time_ms") or 0),
        "critic_triggered": int(row.get("critic_triggered") or 0),
        "fallback_used": int(row.get("fallback_used") or 0),
    }


def _summary(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    selected = [row for row in rows if row["variant"] == variant]
    latencies = [row["latency_ms"] for row in selected]
    passed = sum(row["passed"] for row in selected)
    return {
        "tasks": len(selected),
        "strict_grounded_successes": passed,
        "strict_grounded_success_rate": round(passed / max(1, len(selected)), 4),
        "execution_complete": sum(row["checks"]["execution_complete"] for row in selected),
        "verified_course_evidence": sum(row["checks"]["verified_course_evidence"] for row in selected),
        "relevant_error_addressed": sum(row["checks"]["relevant_error_addressed"] for row in selected),
        "total_tokens": sum(row["tokens"] for row in selected),
        "p95_latency_ms": round(sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * .95))], 1),
        "median_latency_ms": round(statistics.median(latencies), 1),
        "critic_triggered": sum(row["critic_triggered"] for row in selected),
        "fallback_used": sum(row["fallback_used"] for row in selected),
        "check_failures": Counter(
            name for row in selected for name, ok in row["checks"].items() if not ok
        ).most_common(),
    }


def rescore(source: Path) -> dict[str, Any]:
    raw = json.loads(source.read_text(encoding="utf-8"))
    rows = [audit_row(item) for item in raw.get("results") or []]
    variants = ("single_agent_memory", "upgraded_adaptive_tutor")
    return {
        "benchmark_version": "adaptive_tutor_discriminative_12x2_audited_v2",
        "source_artifact": str(source),
        "rescored_at": datetime.now(timezone.utc).isoformat(),
        "new_model_calls": 0,
        "excluded_from_primary_score": {
            "stale_error_ignored": "Fixture incorrectly persisted the stale WrongAnswer as mastered=False.",
            "strategy_sequence_correct": "Architecture-specific internal label, not a shared outcome.",
            "route_sequence_correct": "Strategy-switch cards submitted only a wrong answer but required an advance route.",
            "mastery_changed_after_real_answers": "Worker observation used a fixed synthetic sequence rather than persisted values.",
            "assessment_state_recovered": "Single and Adaptive exposed this state through different fields.",
        },
        "scoring_notes": {
            "relevant_error_addressed": "At least 50% normalized content-term coverage in the final teaching answer.",
            "verified_course_evidence": "At least one source_ref matches the seeded course_definition_* file.",
            "strict_grounded_success": "All audited checks pass.",
        },
        "rows": rows,
        "summary": {variant: _summary(rows, variant) for variant in variants},
        "judge_rows": raw.get("judge_rows") or [],
        "judge_gate": raw.get("judge_gate"),
        "conditions": raw.get("conditions") or {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    artifact = rescore(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(artifact["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
