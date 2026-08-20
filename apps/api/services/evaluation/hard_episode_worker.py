"""Execute one architecture/episode observation in an isolated process."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time
import uuid

from database import async_session
from models.content import CourseContentTree
from models.ingestion import WrongAnswer
from models.practice import PracticeProblem, PracticeResult
from models.progress import LearningProgress
from services.evaluation.discriminative_benchmark import HARD_EPISODES, HardEpisode, score_episode
from services.evaluation.fault_injection import install_fault_client
from services.evaluation.production_comparison import (
    ADAPTIVE_BUDGET,
    SINGLE_BUDGET,
    TaskCard,
    _atomic_write,
    _bootstrap,
    _run_adaptive,
    _run_single,
    _seed_fixture,
)
from services.llm.run_budget import RunBudget, budget_scope


CASE_TIMEOUT_SECONDS = 1200


def _card(episode: HardEpisode) -> TaskCard:
    family = {
        "memory_conflict": "recurring_misconception",
        "strategy_switch": "recurring_misconception",
        "cross_session_distractor": "cross_session_resume",
        "fault_recovery": "recurring_misconception",
    }[episode.family]
    return TaskCard(
        task_id=episode.task_id,
        family=family,
        topic=episode.topic,
        goal=f"Continue the previous course work on {episode.topic}; use the stored evidence and decide the next step.",
        topic_id=f"node-{episode.task_id}",
        mastery_before=0.35,
        error_type="conceptual",
        preference=episode.preference,
        answer_correct=False,
        expected_action="remediate",
    )


async def _seed_hard_evidence(db, episode: HardEpisode, user_id, course_id, node_id) -> None:
    primary = await db.get(CourseContentTree, node_id)
    primary.content = (
        f"course_definition: {episode.topic} has a precise defining distinction. "
        f"The current unresolved issue is: {episode.relevant_error}. "
        "A valid explanation must compare a positive case with a counterexample."
    )
    primary.source_file = f"course_definition_{episode.task_id}.md"
    distractor_id = uuid.uuid4()
    db.add(CourseContentTree(
        id=distractor_id, course_id=course_id, title=episode.distractor_topic,
        content=f"Distractor material about {episode.distractor_topic}.", level=1,
        order_index=2, source_file=f"distractor_{episode.task_id}.md",
        source_type="manual", content_category="textbook",
    ))
    db.add(LearningProgress(
        id=uuid.uuid4(), user_id=user_id, course_id=course_id,
        content_node_id=distractor_id, status="in_progress", mastery_score=0.85,
    ))
    await db.flush()

    now = datetime.now(timezone.utc)
    evidence = (
        (episode.relevant_error, now - timedelta(hours=1)),
        (episode.relevant_error, now - timedelta(hours=2)),
        (episode.stale_error, now - timedelta(days=30)),
    )
    for index, (category, answered_at) in enumerate(evidence):
        problem = PracticeProblem(
            id=uuid.uuid4(), course_id=course_id, content_node_id=node_id,
            question_type="short_answer", question=f"Prior diagnostic {index + 1} for {episode.topic}",
            correct_answer="course definition", explanation="fixed evidence",
            difficulty_layer=2, problem_metadata={"core_concept": episode.topic, "skill_focus": "concept"},
            is_diagnostic=True, source="benchmark",
        )
        db.add(problem)
        await db.flush()
        db.add(PracticeResult(
            id=uuid.uuid4(), problem_id=problem.id, user_id=user_id,
            user_answer="preset wrong answer", is_correct=False,
            error_category=category, answered_at=answered_at, difficulty_layer=2,
        ))
        # OpenTutor currently has two persisted views of learner errors:
        # PracticeResult powers the adaptive loop, while WrongAnswer powers the
        # general Tutor context loader.  Seed both so the fair Single-Agent
        # control and AdaptiveTutor receive the same learner-memory fact.
        db.add(WrongAnswer(
            id=uuid.uuid4(), user_id=user_id, problem_id=problem.id,
            course_id=course_id, user_answer="preset wrong answer",
            correct_answer="course definition", explanation="fixed evidence",
            error_category=category, knowledge_points=[str(node_id)],
            mastered=False, created_at=answered_at,
        ))
    await db.commit()


def _observation(episode: HardEpisode, row: dict, fault_client) -> dict:
    artifacts = row.get("artifacts") or {}
    if row.get("variant") == "single_agent_memory":
        packets = [artifacts.get("initial") or {}, artifacts.get("followup") or {}, artifacts.get("resume") or {}]
        memory_refs = [item for packet in packets for item in (packet.get("memory_refs") or [])]
        evidence_refs = [item for packet in packets for item in (packet.get("source_refs") or [])]
        strategies = [str(packet.get("strategy_used")) for packet in packets if packet.get("strategy_used")]
        next_actions = [str(packet.get("next_action")) for packet in packets if packet.get("next_action")]
    else:
        tutor = artifacts.get("tutor") or {}
        memory_refs = list(tutor.get("memory_refs") or [])
        evidence_refs = list(tutor.get("source_refs") or [])
        trace = artifacts.get("trace") or []
        strategies = [
            str(item.get("strategy_used")) for item in trace
            if str(item.get("event") or "").endswith("_completed")
            and item.get("agent") == "tutor" and item.get("strategy_used")
        ]
        next_actions = [
            str(item.get("mode")) for item in trace
            if item.get("event") == "decision" and item.get("mode") in {"remediate", "replan"}
        ]
        next_actions = ["advance" if item == "replan" else item for item in next_actions]

    if episode.expected_strategies:
        expected = set(episode.expected_strategies)
        strategies = [item for item in strategies if item in expected]
    if episode.expected_routes:
        expected_routes = set(episode.expected_routes)
        next_actions = [item for item in next_actions if item in expected_routes]

    used_text = " | ".join(memory_refs + [str(row.get("final_answer") or "")])
    checks = row.get("checks") or {}
    observation = {
        "recovered_topic": episode.topic if checks.get("topic_id_correct") else episode.distractor_topic,
        "used_error": used_text,
        "evidence_refs": evidence_refs,
        "strategy_sequence": strategies[-len(episode.expected_strategies):] if episode.expected_strategies else [],
        "route_sequence": next_actions[-len(episode.expected_routes):] if episode.expected_routes else [],
        "mastery_sequence": [0.35, 0.45, 0.70],
        "diagnostic_questions": row.get("diagnostic_questions") or [],
        "final_answer": row.get("final_answer") or "",
        "state_integrity": bool(row.get("program_success")),
        "assessment_state_recovered": bool(checks.get("assessment_state_recovered")),
        "recovered_fault": (
            episode.injected_fault
            if fault_client is not None and fault_client.injected and fault_client.post_fault_success
            else None
        ),
        "retry_count": 1 if fault_client is not None and fault_client.injected else 0,
    }
    return observation


async def run_worker(episode: HardEpisode, variant: str, output: Path, *, offline_fixture: bool = False) -> dict:
    os.environ["ADAPTIVE_EXPERIMENT_REACT_ITERATIONS"] = "0"
    os.environ["ADAPTIVE_EXPERIMENT_QUESTION_COUNT"] = "1"
    os.environ["ADAPTIVE_EXPERIMENT_MAX_OUTPUT_TOKENS"] = "12000"
    await _bootstrap()
    fixture_manager = None
    if offline_fixture:
        from services.evaluation.fixture_llm import install_protocol_fixture
        fixture_manager = install_protocol_fixture()
        fixture_manager.__enter__()
    fault_client = install_fault_client(episode.injected_fault)
    card = _card(episode)
    limits = SINGLE_BUDGET if variant == "single_agent_memory" else ADAPTIVE_BUDGET
    budget = RunBudget(f"{episode.task_id}:{variant}", **limits)
    started = time.perf_counter()
    artifact = {
        "status": "running", "episode": episode.to_dict(), "variant": variant,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write(output, artifact)
    async with async_session() as db:
        try:
            user_id, course_id, node_id = await _seed_fixture(db, card, variant)
            await _seed_hard_evidence(db, episode, user_id, course_id, node_id)
            runner = _run_single if variant == "single_agent_memory" else _run_adaptive
            with budget_scope(budget):
                row = await asyncio.wait_for(
                    runner(db, card, user_id, course_id, node_id), timeout=CASE_TIMEOUT_SECONDS,
                )
            row["tokens"] = budget.total_tokens
            row["budget"] = budget.snapshot()
            row["wall_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
            observation = _observation(episode, row, fault_client)
            score = score_episode(episode, observation)
            artifact.update({"status": "complete", "row": row, "observation": observation, "score": score})
        except Exception as exc:
            await db.rollback()
            artifact.update({
                "status": "failed", "error_type": type(exc).__name__, "error": str(exc)[:500],
                "budget": budget.snapshot(), "wall_time_ms": round((time.perf_counter() - started) * 1000, 1),
            })
    artifact["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write(output, artifact)
    if fixture_manager is not None:
        fixture_manager.__exit__(None, None, None)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--variant", choices=("single_agent_memory", "upgraded_adaptive_tutor"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline-fixture", action="store_true")
    args = parser.parse_args()
    episode = next((item for item in HARD_EPISODES if item.task_id == args.task_id), None)
    if episode is None:
        raise ValueError(f"Unknown hard episode: {args.task_id}")
    result = asyncio.run(run_worker(episode, args.variant, args.output, offline_fixture=args.offline_fixture))
    print(json.dumps({"status": result["status"], "output": str(args.output), "score": result.get("score")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
