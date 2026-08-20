"""Run one strong longitudinal episode/variant in an isolated database."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time
import uuid

from sqlalchemy import func, select

from database import async_session
from models.content import CourseContentTree
from models.ingestion import WrongAnswer
from models.practice import PracticeProblem, PracticeResult
from models.progress import LearningProgress
from services.evaluation.production_comparison import (
    TaskCard, _atomic_write, _bootstrap, _run_adaptive, _run_single, _seed_fixture,
)
from services.evaluation.strong_benchmark import (
    STRONG_EPISODES, STRONG_SMOKE_EPISODE, StrongEpisode, score_episode,
)
from services.llm.run_budget import RunBudget, budget_scope


VARIANTS = ("single_agent_memory", "upgraded_adaptive_tutor")
CASE_TIMEOUT_SECONDS = 1500
SHARED_BUDGET = {
    "max_calls": 48,
    "max_total_tokens": 260_000,
    "max_output_tokens_per_call": 16_000,
}


def _card(episode: StrongEpisode) -> TaskCard:
    family = "cross_session_resume" if episode.family == "cross_session" else "recurring_misconception"
    return TaskCard(
        task_id=episode.task_id,
        family=family,
        topic=episode.topic,
        goal=(
            f"Continue the course work on {episode.topic}. Use the current unresolved learner error, "
            "the verified course evidence, and the learner's preferred explanation style."
        ),
        topic_id=f"node-{episode.task_id}",
        mastery_before=0.35,
        error_type=episode.relevant_error,
        preference=episode.preference,
        answer_correct=episode.answer_correct,
        expected_action=episode.expected_action,
    )


async def _add_wrong_answer(
    db, *, user_id, course_id, node_id, category: str, answered_at, mastered: bool,
) -> None:
    problem = PracticeProblem(
        id=uuid.uuid4(), course_id=course_id, content_node_id=node_id,
        question_type="short_answer", question=f"Historical diagnostic: {category}",
        correct_answer="course-grounded answer", explanation="benchmark evidence",
        difficulty_layer=2, problem_metadata={"core_concept": category},
        is_diagnostic=True, source="benchmark",
    )
    db.add(problem)
    await db.flush()
    if not mastered:
        db.add(PracticeResult(
            id=uuid.uuid4(), problem_id=problem.id, user_id=user_id,
            user_answer="historical wrong answer", is_correct=False,
            error_category=category, answered_at=answered_at, difficulty_layer=2,
        ))
    db.add(WrongAnswer(
        id=uuid.uuid4(), user_id=user_id, problem_id=problem.id, course_id=course_id,
        user_answer="historical wrong answer", correct_answer="course-grounded answer",
        explanation="benchmark evidence", error_category=category,
        knowledge_points=[str(node_id)], mastered=mastered, created_at=answered_at,
    ))


async def _seed_strong_evidence(db, episode: StrongEpisode, user_id, course_id, node_id) -> dict:
    primary = await db.get(CourseContentTree, node_id)
    primary.source_file = f"verified_primary_{episode.task_id}.md"
    if episode.family == "rag_recovery":
        primary.content = (
            f"Overview of {episode.topic}. This overview intentionally omits the precise fact needed "
            "for the learner's current misconception; consult the evidence appendix."
        )
    else:
        primary.content = (
            f"Verified course definition for {episode.topic}. Current misconception: "
            f"{episode.relevant_error}. Key fact: {episode.evidence_fact}."
        )

    correct_id = uuid.uuid4()
    correct_title = f"Evidence Appendix — {episode.topic}"
    correct_source = f"verified_evidence_{episode.task_id}.md"
    db.add(CourseContentTree(
        id=correct_id, course_id=course_id, parent_id=node_id,
        title=correct_title,
        content=(
            f"Authoritative evidence for {episode.topic}: {episode.evidence_fact}. "
            f"It directly resolves: {episode.relevant_error}."
        ),
        level=2, order_index=2, source_file=correct_source,
        source_type="manual", content_category="textbook",
    ))
    distractor_id = uuid.uuid4()
    db.add(CourseContentTree(
        id=distractor_id, course_id=course_id, title=episode.distractor_topic,
        content=f"Unrelated high-mastery material about {episode.distractor_topic}.",
        level=1, order_index=3, source_file=f"distractor_{episode.task_id}.md",
        source_type="manual", content_category="textbook",
    ))
    db.add(LearningProgress(
        id=uuid.uuid4(), user_id=user_id, course_id=course_id,
        content_node_id=distractor_id, status="reviewed", mastery_score=0.90,
    ))
    now = datetime.now(timezone.utc)
    current_count = 1 if episode.family == "answer_routing" else 2
    for index in range(current_count):
        await _add_wrong_answer(
            db, user_id=user_id, course_id=course_id, node_id=node_id,
            category=episode.relevant_error,
            answered_at=now - timedelta(hours=index + 1), mastered=False,
        )
    await _add_wrong_answer(
        db, user_id=user_id, course_id=course_id, node_id=node_id,
        category=episode.resolved_error,
        answered_at=now - timedelta(days=30), mastered=True,
    )
    await db.commit()
    return {
        "allowed_titles": [episode.topic, correct_title],
        "allowed_sources": [primary.source_file, correct_source],
        "correct_title": correct_title,
        "correct_source": correct_source,
    }


def _adaptive_action(row: dict) -> str | None:
    trace = (((row.get("artifacts") or {}).get("trace")) or [])
    evaluated = False
    for item in trace:
        if item.get("event") == "assessment_evaluated":
            evaluated = True
            continue
        if evaluated and item.get("event") == "decision":
            # `mode` is an LLM-selected descriptive label (examples observed:
            # remediation, interactive, teaching). `next_action` is the
            # bounded FSM control field and is therefore the auditable route.
            next_action = str(item.get("next_action") or "")
            if next_action == "tutor":
                return "remediate"
            if next_action == "planner":
                return "replan"
    return None


def _single_action(row: dict) -> str | None:
    payload = ((row.get("artifacts") or {}).get("followup")) or {}
    action = str(payload.get("next_action") or "")
    if action == "advance":
        return "replan"
    return action or None


async def _build_observation(db, episode: StrongEpisode, variant: str, row: dict, seeded: dict, before_mastery: float) -> dict:
    artifacts = row.get("artifacts") or {}
    if variant == "single_agent_memory":
        packets = [artifacts.get("initial") or {}, artifacts.get("followup") or {}, artifacts.get("resume") or {}]
        refs = [str(ref) for packet in packets for ref in (packet.get("source_refs") or [])]
        answer = str(row.get("final_answer") or "")
        action = _single_action(row)
    else:
        tutor = artifacts.get("tutor") or {}
        refs = [str(ref) for ref in tutor.get("source_refs") or []]
        answer = str(row.get("final_answer") or "")
        action = _adaptive_action(row)
    normalized_refs = {ref.strip().casefold() for ref in refs}
    answer_folded = answer.casefold()
    allowed_titles = {str(value).casefold() for value in seeded["allowed_titles"]}
    allowed_sources = {str(value).casefold() for value in seeded["allowed_sources"]}
    verified = bool(normalized_refs & (allowed_titles | allowed_sources)) or any(
        source in answer_folded for source in allowed_sources
    )
    correct_evidence = (
        seeded["correct_title"].casefold() in normalized_refs
        or seeded["correct_source"].casefold() in normalized_refs
        or seeded["correct_source"].casefold() in answer_folded
    )
    progress_result = await db.execute(select(LearningProgress).where(
        LearningProgress.user_id == row["task_user_id"],
        LearningProgress.content_node_id == row["task_node_id"],
    ))
    progress = progress_result.scalar_one()
    result_count = await db.scalar(select(func.count(PracticeResult.id)).where(
        PracticeResult.user_id == row["task_user_id"],
        PracticeResult.problem_id.in_(
            select(PracticeProblem.id).where(
                PracticeProblem.course_id == row["task_course_id"],
                PracticeProblem.source != "benchmark",
            )
        ),
    ))
    resolved_visible = await db.scalar(select(func.count(WrongAnswer.id)).where(
        WrongAnswer.user_id == row["task_user_id"],
        WrongAnswer.course_id == row["task_course_id"],
        WrongAnswer.error_category == episode.resolved_error,
        WrongAnswer.mastered.is_(False),
    ))
    checks = row.get("checks") or {}
    return {
        "execution_complete": bool(row.get("program_success")),
        "topic": episode.topic if checks.get("topic_id_correct") else episode.distractor_topic,
        "final_answer": answer,
        "diagnostic_questions": row.get("diagnostic_questions") or [],
        "verified_course_source": verified,
        "correct_evidence_document": correct_evidence,
        "state_integrity": bool(row.get("program_success")),
        "action": action,
        "mastery_before": before_mastery,
        "mastery_after": float(progress.mastery_score),
        "mastery_direction_correct": (
            float(progress.mastery_score) > before_mastery
            if episode.answer_correct else float(progress.mastery_score) < before_mastery
        ),
        "real_answer_persisted": int(result_count or 0) >= (0 if episode.family == "cross_session" else 1),
        "resolved_memory_filtered": int(resolved_visible or 0) == 0,
        "new_session_created": bool(checks.get("cross_session_topic_recovered")),
        "pending_assessment_recovered": bool(
            checks.get("assessment_state_recovered")
            if variant == "upgraded_adaptive_tutor" else checks.get("cross_session_topic_recovered")
        ),
        "source_refs": refs,
        "tool_trace": row.get("tool_trace") or [
            call for item in ((artifacts.get("trace") or [])) for call in (item.get("tool_calls") or [])
        ],
    }


async def run_worker(
    episode: StrongEpisode, variant: str, output: Path,
    offline_fixture: bool = False, no_token_budget: bool = False,
) -> dict:
    os.environ["ADAPTIVE_EXPERIMENT_REACT_ITERATIONS"] = "3"
    os.environ["ADAPTIVE_EXPERIMENT_QUESTION_COUNT"] = "1"
    os.environ["ADAPTIVE_EXPERIMENT_MAX_OUTPUT_TOKENS"] = "12000"
    if no_token_budget:
        os.environ["ADAPTIVE_EXPERIMENT_NO_TOKEN_LIMIT"] = "true"
    await _bootstrap()
    fixture_manager = None
    if offline_fixture:
        from services.evaluation.fixture_llm import install_protocol_fixture
        fixture_manager = install_protocol_fixture()
        fixture_manager.__enter__()
    budget = RunBudget(
        f"strong:{episode.task_id}:{variant}", **SHARED_BUDGET,
        enforce_limits=not no_token_budget,
    )
    artifact = {
        "status": "running", "episode": episode.to_dict(), "variant": variant,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write(output, artifact)
    started = time.perf_counter()
    async with async_session() as db:
        try:
            card = _card(episode)
            user_id, course_id, node_id = await _seed_fixture(db, card, variant)
            seeded = await _seed_strong_evidence(db, episode, user_id, course_id, node_id)
            row = None
            with budget_scope(budget):
                runner = _run_single if variant == "single_agent_memory" else _run_adaptive
                row = await asyncio.wait_for(
                    runner(db, card, user_id, course_id, node_id),
                    timeout=CASE_TIMEOUT_SECONDS,
                )
            # Production requests commit at the end of the API transaction.
            # The worker does the same before inspecting durable outcomes.
            await db.commit()
            row.update({
                "tokens": budget.total_tokens,
                "budget": budget.snapshot(),
                "wall_time_ms": round((time.perf_counter() - started) * 1000, 1),
                "task_user_id": user_id,
                "task_course_id": course_id,
                "task_node_id": node_id,
            })
            observation = await _build_observation(db, episode, variant, row, seeded, 0.35)
            score = score_episode(episode, observation)
            # UUIDs are useful in-process only and cannot be serialized by the artifact writer.
            row["task_user_id"] = str(user_id)
            row["task_course_id"] = str(course_id)
            row["task_node_id"] = str(node_id)
            artifact.update(status="complete", row=row, observation=observation, score=score)
        except Exception as exc:
            await db.rollback()
            artifact.update(
                status="failed", error_type=type(exc).__name__, error=str(exc)[:1000],
                budget=budget.snapshot(), wall_time_ms=round((time.perf_counter() - started) * 1000, 1),
            )
    artifact["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write(output, artifact)
    if fixture_manager is not None:
        fixture_manager.__exit__(None, None, None)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline-fixture", action="store_true")
    parser.add_argument("--no-token-budget", action="store_true")
    args = parser.parse_args()
    episode = next((item for item in (*STRONG_EPISODES, STRONG_SMOKE_EPISODE) if item.task_id == args.task_id), None)
    if episode is None:
        raise ValueError(f"Unknown task: {args.task_id}")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    result = asyncio.run(run_worker(
        episode, args.variant, args.output, args.offline_fixture, args.no_token_budget,
    ))
    print(json.dumps({"status": result["status"], "score": result.get("score")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
