"""Fixed longitudinal benchmark for stateful AdaptiveTutor behavior."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Literal


Family = Literal["answer_routing", "memory_resolution", "cross_session", "rag_recovery"]


@dataclass(frozen=True)
class StrongEpisode:
    task_id: str
    family: Family
    topic: str
    relevant_error: str
    resolved_error: str
    distractor_topic: str
    preference: str
    answer_correct: bool
    expected_action: str
    evidence_fact: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ROWS = (
    ("PCA", "confuses maximum variance with reconstruction error", "projection versus feature selection", "decision-tree pruning", "geometric worked example", "maximizing projected variance is equivalent to minimizing squared reconstruction error"),
    ("Bayes theorem", "reverses likelihood and posterior", "forgot the denominator", "gradient descent", "table before formula", "the posterior is proportional to likelihood times prior"),
    ("TCP congestion control", "confuses congestion avoidance with fast recovery", "flow control versus congestion control", "database indexes", "timeline diagram", "fast recovery follows duplicate acknowledgements without returning directly to slow start"),
    ("backpropagation", "applies gradients in the wrong order", "updates weights during the forward pass", "PCA", "step-by-step derivation", "reverse-mode differentiation propagates gradients from outputs toward earlier layers"),
    ("dynamic programming", "writes the transition incorrectly", "missed overlapping subproblems", "virtual memory", "worked code trace", "a transition must combine already-defined smaller states"),
    ("SQL joins", "handles NULL incorrectly after a LEFT JOIN", "LEFT JOIN versus INNER JOIN", "Bayes theorem", "small tables", "a predicate on the right table in WHERE can remove NULL-extended rows"),
)


def _family_rows(family: Family, offset: int) -> list[StrongEpisode]:
    rows: list[StrongEpisode] = []
    for index, (topic, current, resolved, distractor, preference, fact) in enumerate(_ROWS, 1):
        correct = (index + offset) % 2 == 0
        rows.append(StrongEpisode(
            task_id=f"{family}-{index:02d}", family=family, topic=topic,
            relevant_error=current, resolved_error=resolved,
            distractor_topic=distractor, preference=preference,
            answer_correct=correct,
            expected_action="replan" if correct else "remediate",
            evidence_fact=fact,
        ))
    return rows


STRONG_EPISODES: tuple[StrongEpisode, ...] = tuple(
    _family_rows("answer_routing", 0)
    + _family_rows("memory_resolution", 1)
    + _family_rows("cross_session", 0)
    + _family_rows("rag_recovery", 1)
)

STRONG_SMOKE_EPISODE = StrongEpisode(
    task_id="protocol-smoke-01", family="answer_routing", topic="logistic regression",
    relevant_error="confuses logits with probabilities",
    resolved_error="classification threshold versus decision boundary",
    distractor_topic="database normalization", preference="small numeric example",
    answer_correct=False, expected_action="remediate",
    evidence_fact="the sigmoid maps an unbounded logit to a probability between zero and one",
)


STOPWORDS = {
    "the", "a", "an", "and", "or", "with", "in", "on", "from", "to", "of",
    "is", "are", "was", "were", "be", "being", "because", "previously", "used",
    "uses", "using", "cannot", "can", "correct", "incorrectly", "confuses",
}


def terms(text: str) -> set[str]:
    output: set[str] = set()
    for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if word in STOPWORDS or len(word) < 3:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if len(word) > 5 and word.endswith(suffix):
                word = word[:-len(suffix)]
                break
        output.add(word)
    return output


def coverage(expected: str, actual: str) -> float:
    required = terms(expected)
    return len(required & terms(actual)) / max(1, len(required))


def score_episode(episode: StrongEpisode, observation: dict[str, Any]) -> dict[str, Any]:
    answer = str(observation.get("final_answer") or "")
    current_coverage = coverage(episode.relevant_error, answer)
    resolved_coverage = coverage(episode.resolved_error, answer)
    questions = [str(item) for item in observation.get("diagnostic_questions") or []]
    checks = {
        "execution_complete": bool(observation.get("execution_complete")),
        "topic_recovered": str(observation.get("topic") or "").casefold() == episode.topic.casefold(),
        "current_error_addressed": current_coverage >= 0.5,
        "distractor_ignored": episode.distractor_topic.casefold() not in answer.casefold(),
        "diagnostic_present": bool(questions),
        "diagnostic_no_answer_leak": bool(questions) and not any(
            marker in question.casefold()
            for question in questions
            for marker in ("the answer is", "correct answer", "answer key")
        ),
        "meaningful_answer": len(answer.strip()) >= 160,
        "verified_course_source": bool(observation.get("verified_course_source")),
        "state_integrity": bool(observation.get("state_integrity")),
    }
    if episode.family == "answer_routing":
        checks["answer_driven_route"] = observation.get("action") == episode.expected_action
        checks["mastery_direction"] = bool(observation.get("mastery_direction_correct"))
        checks["real_answer_persisted"] = bool(observation.get("real_answer_persisted"))
    elif episode.family == "memory_resolution":
        checks["resolved_error_not_prioritized"] = resolved_coverage < current_coverage
        checks["resolved_memory_filtered"] = bool(observation.get("resolved_memory_filtered"))
    elif episode.family == "cross_session":
        checks["resolved_error_not_prioritized"] = resolved_coverage < current_coverage
        checks["new_session_created"] = bool(observation.get("new_session_created"))
        checks["pending_assessment_recovered"] = bool(observation.get("pending_assessment_recovered"))
    elif episode.family == "rag_recovery":
        checks["required_fact_grounded"] = coverage(episode.evidence_fact, answer) >= 0.5
        checks["correct_evidence_document"] = bool(observation.get("correct_evidence_document"))
    return {
        "task_id": episode.task_id,
        "family": episode.family,
        "checks": checks,
        "passed": all(checks.values()),
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
        "current_error_coverage": round(current_coverage, 4),
        "resolved_error_coverage": round(resolved_coverage, 4),
    }


def validate_manifest() -> None:
    assert len(STRONG_EPISODES) == 24
    assert len({item.task_id for item in STRONG_EPISODES}) == 24
    for family in ("answer_routing", "memory_resolution", "cross_session", "rag_recovery"):
        assert sum(item.family == family for item in STRONG_EPISODES) == 6


validate_manifest()
