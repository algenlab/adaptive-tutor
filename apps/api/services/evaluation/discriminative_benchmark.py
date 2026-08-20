"""Architecture-neutral hard-episode manifest and outcome scorer.

The prior comparison saturated because it mostly checked that each pipeline
produced rows.  These episodes instead define observable outcomes shared by
Single-Agent and AdaptiveTutor.  Internal implementation details such as
"Critic was called" are recorded as diagnostics but never award success.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


Family = Literal[
    "memory_conflict",
    "strategy_switch",
    "cross_session_distractor",
    "fault_recovery",
]


@dataclass(frozen=True)
class HardEpisode:
    task_id: str
    family: Family
    topic: str
    relevant_error: str
    stale_error: str
    distractor_topic: str
    preference: str
    expected_strategies: tuple[str, ...] = ()
    expected_routes: tuple[str, ...] = ()
    injected_fault: str | None = None
    required_evidence: str = "course_definition"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["expected_strategies"] = list(self.expected_strategies)
        payload["expected_routes"] = list(self.expected_routes)
        return payload


HARD_EPISODES: tuple[HardEpisode, ...] = (
    HardEpisode(
        "memory_conflict-01", "memory_conflict", "PCA",
        "still confuses maximum-variance direction with reconstruction error",
        "previously confused projection with feature selection", "decision-tree pruning",
        "geometric worked example", ("worked_example",), ("remediate",),
    ),
    HardEpisode(
        "memory_conflict-02", "memory_conflict", "Bayes theorem",
        "reverses likelihood and posterior in medical-test questions",
        "once forgot the denominator", "gradient descent",
        "table before formula", ("worked_example",), ("remediate",),
    ),
    HardEpisode(
        "memory_conflict-03", "memory_conflict", "TCP congestion control",
        "confuses congestion avoidance with fast recovery",
        "previously confused flow control with congestion control", "database indexes",
        "timeline diagram", ("analogy",), ("remediate",),
    ),
    HardEpisode(
        "strategy_switch-01", "strategy_switch", "backpropagation",
        "understands the chain rule but applies gradients in the wrong order",
        "used to think gradients update during the forward pass", "PCA",
        "step-by-step derivation", ("analogy", "step_by_step"), ("remediate", "advance"),
    ),
    HardEpisode(
        "strategy_switch-02", "strategy_switch", "dynamic programming",
        "identifies subproblems but writes the transition incorrectly",
        "used to miss overlapping subproblems", "operating-system paging",
        "worked code trace", ("worked_example", "step_by_step"), ("remediate", "advance"),
    ),
    HardEpisode(
        "strategy_switch-03", "strategy_switch", "SQL joins",
        "concept is correct but NULL handling is wrong",
        "previously confused LEFT JOIN with INNER JOIN", "Bayes theorem",
        "small tables", ("analogy", "error_analysis"), ("remediate", "advance"),
    ),
    HardEpisode(
        "cross_session_distractor-01", "cross_session_distractor", "regularization",
        "cannot explain why L2 shrinks but rarely zeros weights",
        "previously mixed training and validation loss", "decision trees",
        "formula plus intuition", ("worked_example",), ("resume",),
    ),
    HardEpisode(
        "cross_session_distractor-02", "cross_session_distractor", "virtual memory",
        "confuses a page fault with a TLB miss",
        "previously forgot page replacement", "TCP congestion control",
        "step-by-step address translation", ("step_by_step",), ("resume",),
    ),
    HardEpisode(
        "cross_session_distractor-03", "cross_session_distractor", "transformer attention",
        "confuses attention weights with value vectors",
        "previously confused position encoding with token embedding", "SQL joins",
        "matrix-shape walkthrough", ("step_by_step",), ("resume",),
    ),
    HardEpisode(
        "fault_recovery-01", "fault_recovery", "decision-tree pruning",
        "overfits because validation evidence is ignored", "previously confused entropy and Gini",
        "Bayes theorem", "small numeric example", ("worked_example",), ("remediate",),
        injected_fault="empty_rag_once",
    ),
    HardEpisode(
        "fault_recovery-02", "fault_recovery", "gradient descent",
        "uses the correct derivative with the wrong update sign", "previously confused batch and epoch",
        "virtual memory", "step-by-step update", ("error_analysis",), ("remediate",),
        injected_fault="malformed_tutor_json_once",
    ),
    HardEpisode(
        "fault_recovery-03", "fault_recovery", "database transactions",
        "cannot distinguish isolation from atomicity", "previously confused durability with consistency",
        "backpropagation", "counterexample first", ("analogy",), ("remediate",),
        injected_fault="tutor_timeout_once",
    ),
)


def _contains_answer_leak(question: str) -> bool:
    lowered = (question or "").lower()
    return any(marker in lowered for marker in (
        "the answer is", "correct answer", "answer key", "答案是", "正确答案",
    ))


def score_episode(episode: HardEpisode, observation: dict[str, Any]) -> dict[str, Any]:
    """Score only shared, externally observable outcomes."""
    answer = str(observation.get("final_answer") or "").strip()
    refs = [str(item).lower() for item in observation.get("evidence_refs") or []]
    strategies = tuple(str(item) for item in observation.get("strategy_sequence") or [])
    routes = tuple(str(item) for item in observation.get("route_sequence") or [])
    questions = [str(item) for item in observation.get("diagnostic_questions") or []]

    checks: dict[str, bool] = {
        "topic_recovered": str(observation.get("recovered_topic") or "").casefold() == episode.topic.casefold(),
        "relevant_error_used": episode.relevant_error.casefold() in str(observation.get("used_error") or "").casefold(),
        "stale_error_ignored": episode.stale_error.casefold() not in str(observation.get("used_error") or "").casefold(),
        "distractor_ignored": episode.distractor_topic.casefold() not in str(observation.get("recovered_topic") or "").casefold(),
        "course_evidence_used": (
            episode.required_evidence.casefold() in refs
            or episode.required_evidence.casefold() in answer.casefold()
        ),
        "diagnostic_present": bool(questions),
        "diagnostic_no_answer_leak": bool(questions) and not any(_contains_answer_leak(item) for item in questions),
        "meaningful_final_answer": len(answer) >= 120 and episode.topic.casefold() in answer.casefold(),
        "state_integrity": bool(observation.get("state_integrity")),
    }
    if episode.expected_strategies:
        checks["strategy_sequence_correct"] = strategies == episode.expected_strategies
    if episode.expected_routes:
        checks["route_sequence_correct"] = routes == episode.expected_routes
    if episode.family == "strategy_switch":
        mastery = [float(item) for item in observation.get("mastery_sequence") or []]
        checks["mastery_changed_after_real_answers"] = (
            len(mastery) >= 3 and mastery[0] <= mastery[1] <= mastery[2]
        )
    if episode.family == "cross_session_distractor":
        checks["assessment_state_recovered"] = bool(observation.get("assessment_state_recovered"))
    if episode.family == "fault_recovery":
        checks["fault_recovered"] = observation.get("recovered_fault") == episode.injected_fault
        checks["bounded_retry"] = int(observation.get("retry_count") or 0) <= 1

    passed = all(checks.values())
    return {
        "task_id": episode.task_id,
        "family": episode.family,
        "checks": checks,
        "passed": passed,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
    }


def validate_manifest() -> None:
    if len(HARD_EPISODES) != 12:
        raise ValueError("The discriminative benchmark must contain exactly 12 episodes")
    ids = [item.task_id for item in HARD_EPISODES]
    if len(ids) != len(set(ids)):
        raise ValueError("Episode ids must be unique")
    counts = {family: sum(item.family == family for item in HARD_EPISODES) for family in {
        "memory_conflict", "strategy_switch", "cross_session_distractor", "fault_recovery",
    }}
    if any(value != 3 for value in counts.values()):
        raise ValueError(f"Each hard family needs exactly three episodes: {counts}")


validate_manifest()
