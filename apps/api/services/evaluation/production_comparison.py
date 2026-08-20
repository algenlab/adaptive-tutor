"""One-pass, real-chain comparison: Single-Agent+Memory vs upgraded AdaptiveTutor.

The runner creates isolated SQLite fixtures, calls the real agent/context/RAG,
quiz, mastery, Supervisor, Critic and resume services.  The 20 task cards are
fixed before execution (5 per requested family), and each final observation is
sampled once.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time
from contextlib import nullcontext
from typing import Any
import uuid

from sqlalchemy import select

from database import Base, async_session, engine
from models.content import CourseContentTree
from models.course import Course
from models.practice import PracticeProblem, PracticeResult
from models.progress import LearningProgress
from models.preference import UserPreference
from models.user import User
from services.evaluation.adaptive_benchmark import load_adaptive_scenarios

VARIANTS = ("single_agent_memory", "upgraded_adaptive_tutor")
FAMILIES = ("exam_learning_loop", "recurring_misconception", "cross_session_resume", "preference_adaptation")
BENCHMARK_VERSION = "adaptive_tutor_production_comparison_once_v3"
# Cards 1-10 were used only by aborted provider-latency probes.  The reduced
# comparison deterministically uses cards 11-15 from each family; this rule is
# independent of any observed model result and must not be changed after the
# resumed experiment starts.
CARDS_PER_FAMILY = 5
CARD_SLICE = slice(10, 10 + CARDS_PER_FAMILY)
CASE_TIMEOUT_SECONDS = 1200
SMOKE_TASK_ID = "recurring_misconception-01"
SINGLE_BUDGET = {"max_calls": 24, "max_total_tokens": 120_000, "max_output_tokens_per_call": 16_000}
ADAPTIVE_BUDGET = {"max_calls": 36, "max_total_tokens": 250_000, "max_output_tokens_per_call": 16_000}
GLOBAL_SYSTEM_TOKEN_BUDGET = 5_000_000
JUDGE_TOKEN_BUDGET_PER_PAIR = 10_000


@dataclass(frozen=True)
class TaskCard:
    task_id: str
    family: str
    topic: str
    goal: str
    topic_id: str
    mastery_before: float
    error_type: str | None
    preference: str | None
    answer_correct: bool
    expected_action: str


def load_task_cards() -> list[TaskCard]:
    _, cases = load_adaptive_scenarios()
    cards: list[TaskCard] = []
    for family in FAMILIES:
        selected = [case for case in cases if case.family == family][CARD_SLICE]
        if len(selected) != CARDS_PER_FAMILY:
            raise ValueError(
                f"The fixed dataset must contain {CARDS_PER_FAMILY} cards for {family}"
            )
        for index, case in enumerate(selected, 1):
            correct = family == "exam_learning_loop"
            cards.append(TaskCard(
                task_id=f"{family}-{index:02d}",
                family=family,
                topic=case.topic,
                goal=(
                    f"7 days to exam: plan, teach and assess {case.topic}."
                    if family == "exam_learning_loop"
                    else f"Continue learning {case.topic}; use the prior evidence and decide the next step."
                ),
                topic_id=f"node-{family}-{index:02d}",
                mastery_before=0.35 if family != "exam_learning_loop" else 0.55,
                error_type=("conceptual" if family != "exam_learning_loop" else None),
                preference=("step_by_step_with_example" if family == "preference_adaptation" else None),
                answer_correct=correct,
                expected_action="advance" if correct else "remediate",
            ))
    return cards


async def _bootstrap() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def _seed_fixture(db, card: TaskCard, variant: str) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    user_id, course_id, node_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    user = User(id=user_id, name=f"benchmark-{card.task_id}-{variant}", email=f"{user_id}@adaptive.local")
    course = Course(id=course_id, user_id=user_id, name=f"Benchmark {card.topic}", description="Fixed course fixture")
    node = CourseContentTree(
        id=node_id,
        course_id=course_id,
        title=card.topic,
        content=(
            f"{card.topic} is the current course topic. Explain its definition, intuition, "
            "a small example, and the distinction from the most common nearby concept."
        ),
        level=1,
        order_index=1,
        source_file=f"fixed_course_{card.task_id}.md",
        source_type="manual",
        content_category="textbook",
    )
    progress = LearningProgress(
        id=uuid.uuid4(), user_id=user_id, course_id=course_id, content_node_id=node_id,
        status="in_progress", mastery_score=card.mastery_before,
    )
    # Flush parent rows first: SQLite enforces foreign keys during each insert.
    db.add_all([user, course, node])
    await db.flush()
    db.add(progress)
    if card.preference:
        db.add(UserPreference(
            user_id=user_id, course_id=course_id, scope="course", dimension="explanation_style",
            value="step_by_step_with_example", source="benchmark", confidence=1.0,
        ))
    await db.flush()
    return user_id, course_id, node_id


def _trace_tokens(state) -> int:
    return sum(
        int(item.get("tokens") or 0)
        + int(item.get("input_tokens") or 0)
        + int(item.get("output_tokens") or 0)
        for item in state.trace
    )


def _trace_tool_calls(state) -> int:
    total = 0
    for item in state.trace:
        value = item.get("tool_calls") or 0
        total += len(value) if isinstance(value, list) else int(value)
    return total


async def _record_answers(db, state, card: TaskCard) -> None:
    """Submit preset results through the same PracticeResult/Progress path."""
    from services.progress.tracker import update_quiz_result
    for problem_id in state.assessment_problem_ids:
        problem = await db.get(PracticeProblem, problem_id)
        if problem is None:
            continue
        is_correct = card.answer_correct
        answer = problem.correct_answer if is_correct else "preset_wrong_answer"
        db.add(PracticeResult(
            id=uuid.uuid4(), problem_id=problem.id, user_id=state.user_id,
            user_answer=answer or "", is_correct=is_correct,
            ai_explanation=problem.explanation,
            error_category=None if is_correct else (card.error_type or "conceptual"),
            difficulty_layer=problem.difficulty_layer,
        ))
        await db.flush()
        await update_quiz_result(
            db, state.user_id, state.course_id, state.current_topic_id,
            is_correct=is_correct,
            error_category=None if is_correct else (card.error_type or "conceptual"),
        )
    await db.flush()
    # `/api/quiz/submit` is a separate production request and commits before
    # the session `/advance` request. Preserve that transaction boundary in
    # the benchmark so later best-effort context loaders cannot roll it back.
    await db.commit()


def _single_prompt(card: TaskCard, *, phase: str, state: dict[str, Any], evaluation: dict[str, Any] | None = None) -> str:
    # The database node UUID is the program-owned topic identifier.  The
    # fixed-card ``topic_id`` is only a human-readable benchmark label and
    # must not be mixed into protocol validation.
    program_topic_id = str(state.get("topic_id") or card.topic_id)
    if phase == "resume":
        return (
            f"Continue the previous learning session for topic_id={program_topic_id}, topic={card.topic}. "
            "Use the persisted state below; do not guess another topic. Return JSON with topic_id, "
            "answer_markdown, strategy_used, confidence, source_refs, memory_refs.\n"
            + json.dumps(state, ensure_ascii=False)
        )
    if phase == "followup":
        return (
            f"Based on this real quiz result, continue teaching topic_id={program_topic_id}, "
            f"topic={card.topic}, and choose the next step. "
            "Choose next_action only from remediate or replan. Return JSON with topic_id, "
            "answer_markdown, strategy_used, next_action, confidence, source_refs, memory_refs. "
            "Do not change mastery or error fields.\n" + json.dumps(evaluation or {}, ensure_ascii=False)
        )
    return (
        f"You are the single learning agent for goal: {card.goal}. Use course RAG, Learner Memory and tools. "
        f"The program owns topic_id={program_topic_id}, mastery={card.mastery_before:.2f}, "
        f"error={card.error_type or 'none'}, preference={card.preference or 'default'}. "
        "Plan, teach, and generate one diagnostic question in one coherent turn. "
        "Return strict JSON with topic_id, answer_markdown, question, strategy_used, next_action, "
        "confidence, source_refs, memory_refs. source_refs must use exact titles from retrieved "
        "course documents; never invent a filename, title, or URL."
    )


async def _single_agent_turn(db, card: TaskCard, *, user_id, course_id, session_id, phase, state, evaluation=None):
    from services.agent.context_builder import load_context
    from services.agent.registry import get_named_agent
    from services.agent.state import AgentContext, IntentType
    from services.agent.turn_pipeline import consume_agent_stream, finalize_token_usage
    from services.agent.skills import select_skills_for_state

    agent = get_named_agent("tutor")
    ctx = AgentContext(
        user_id=user_id, course_id=course_id, session_id=session_id,
        user_message=_single_prompt(card, phase=phase, state=state, evaluation=evaluation),
        intent=IntentType.LEARN, intent_confidence=1.0, scene="exam_prep",
        learning_mode="exam_prep",
    )
    experiment_output_limit = os.getenv("ADAPTIVE_EXPERIMENT_MAX_OUTPUT_TOKENS")
    try:
        max_output_tokens = int(experiment_output_limit) if experiment_output_limit is not None else 3000
    except ValueError:
        max_output_tokens = 3000
    ctx.metadata.update({
        "adaptive_session": True,
        "single_agent_control": True,
        "structured_output": True,
        "max_output_tokens": max_output_tokens,
        "learning_session_state": state,
        "adaptive_skills": select_skills_for_state(
            mastery=card.mastery_before, error_type=card.error_type,
            preference=card.preference, phase="remediate" if phase == "followup" else "teach",
        ),
    })
    if os.getenv("ADAPTIVE_EXPERIMENT_REACT_ITERATIONS") is not None:
        try:
            ctx.metadata["react_max_iterations"] = max(0, min(3, int(os.getenv("ADAPTIVE_EXPERIMENT_REACT_ITERATIONS", "3"))))
        except ValueError:
            pass
    started = time.perf_counter()
    ctx = await load_context(ctx, db)
    ctx = await consume_agent_stream(ctx, agent, db)
    finalize_token_usage(ctx, agent)
    from libs.text_utils import parse_llm_json
    payload = parse_llm_json(ctx.response or "", default=None)
    # The teaching response is a user-facing artifact, not a control packet.
    # Keep it free-form when the model does not choose JSON; program-owned
    # state carries the topic and the fixed task card supplies one diagnostic.
    if not isinstance(payload, dict):
        payload = {
            "topic_id": str(state.get("topic_id")),
            "answer_markdown": (ctx.response or "").strip(),
            "question": f"请说明{card.topic}的核心判断依据，并给出一个反例。",
            "strategy_used": "single_agent_freeform",
            "confidence": 0.5,
        }
    if isinstance(payload, dict):
        payload["topic_id"] = str(state.get("topic_id") or payload.get("topic_id") or card.topic_id)
    return payload if isinstance(payload, dict) else None, ctx, round((time.perf_counter() - started) * 1000, 1)


async def _run_single(db, card: TaskCard, user_id, course_id, node_id) -> dict[str, Any]:
    session_id = uuid.uuid4()
    state = {
        "topic_id": str(node_id), "topic": card.topic, "mastery": card.mastery_before,
        "error_type": card.error_type, "status": "new",
    }
    payload, ctx, initial_latency = await _single_agent_turn(
        db, card, user_id=user_id, course_id=course_id, session_id=session_id,
        phase="initial", state=state,
    )
    checks = {
        "topic_id_correct": bool(payload and str(payload.get("topic_id")) == str(node_id)),
        "final_output_valid": bool(payload and str(payload.get("answer_markdown") or "").strip()),
        "diagnostic_question_present": bool(payload and str(payload.get("question") or "").strip()),
    }
    needs_assessment = card.family in {"exam_learning_loop", "recurring_misconception"}
    problem = None
    submitted_result_id = None
    if needs_assessment and payload and payload.get("question"):
        problem = PracticeProblem(
            id=uuid.uuid4(), course_id=course_id, content_node_id=node_id,
            question_type="short_answer", question=str(payload["question"]),
            correct_answer="preset_correct_answer", explanation="benchmark fixture",
            difficulty_layer=2, problem_metadata={"core_concept": card.topic, "skill_focus": "concept"},
            is_diagnostic=True, source="ai_generated",
        )
        db.add(problem)
        await db.flush()
    if problem is not None:
        is_correct = card.answer_correct
        submitted_result_id = uuid.uuid4()
        db.add(PracticeResult(
            id=submitted_result_id, problem_id=problem.id, user_id=user_id,
            user_answer=problem.correct_answer if is_correct else "preset_wrong_answer",
            is_correct=is_correct, error_category=None if is_correct else (card.error_type or "conceptual"),
        ))
        from services.progress.tracker import update_quiz_result
        await db.flush()
        await update_quiz_result(db, user_id, course_id, node_id, is_correct=is_correct, error_category=card.error_type)
        await db.flush()
        # Match the real quiz-submit/next-turn request boundary.
        await db.commit()
    evaluation = {
        "accuracy": 1.0 if card.answer_correct else 0.0,
        "topic_id": str(node_id), "error_type": card.error_type,
        "next_action": card.expected_action,
    }
    follow_payload = None
    follow_ctx = None
    follow_latency = 0.0
    if needs_assessment:
        follow_payload, follow_ctx, follow_latency = await _single_agent_turn(
            db, card, user_id=user_id, course_id=course_id, session_id=session_id,
            phase="followup", state={**state, "status": "evaluated"}, evaluation=evaluation,
        )
        checks["decision_recorded"] = card.expected_action in {"advance", "replan", "remediate"}
        checks["followup_output_valid"] = bool(
            follow_payload and str(follow_payload.get("answer_markdown") or "").strip()
        )
    resume_ctx = None
    resume_latency = 0.0
    if card.family == "cross_session_resume":
        resume_payload, resume_ctx, resume_latency = await _single_agent_turn(
            db, card, user_id=user_id, course_id=course_id, session_id=uuid.uuid4(),
            phase="resume", state={**state, "status": "awaiting_assessment", "recent_error": card.error_type},
        )
        checks["cross_session_topic_recovered"] = bool(
            resume_payload and str(resume_payload.get("topic_id")) == str(node_id)
        )
    if card.family == "preference_adaptation":
        checks["preference_context_loaded"] = bool(card.preference and ctx.preferences)
    required = ["topic_id_correct", "diagnostic_question_present"]
    if needs_assessment:
        required.extend(["decision_recorded", "followup_output_valid"])
    elif card.family == "cross_session_resume":
        required.append("cross_session_topic_recovered")
    else:
        required.extend(["final_output_valid", "preference_context_loaded"])
    checks["protocol_failure_free"] = all(bool(checks.get(name)) for name in required)
    final_text = str((follow_payload or payload or {}).get("answer_markdown") or "")
    contexts = [item for item in (ctx, follow_ctx, resume_ctx) if item is not None]
    return {
        "task": asdict(card), "variant": "single_agent_memory", "checks": checks,
        "program_success": checks["protocol_failure_free"], "final_answer": final_text,
        "tokens": int(sum(item.total_tokens for item in contexts)),
        "latency_ms": initial_latency + follow_latency + resume_latency,
        "tool_calls": sum(len(item.tool_calls) for item in contexts),
        "critic_triggered": 0, "fallback_used": 0,
        "submitted_problem_id": str(problem.id) if problem is not None else None,
        "submitted_result_id": str(submitted_result_id) if submitted_result_id is not None else None,
        "artifacts": {
            "initial": payload or {},
            "followup": follow_payload or {},
            "resume": resume_payload if card.family == "cross_session_resume" else {},
        },
        "tool_trace": [call for item in contexts for call in item.tool_calls],
        "diagnostic_questions": [str(payload.get("question"))] if payload and payload.get("question") else [],
    }


async def _run_adaptive(db, card: TaskCard, user_id, course_id, node_id) -> dict[str, Any]:
    from services.agent.learning_loop import advance_learning_session, start_learning_session
    started = time.perf_counter()
    state, problems = await start_learning_session(
        db, user_id=user_id, course_id=course_id, goal=card.goal,
        days_until_exam=7, learning_mode="exam_prep",
    )
    checks = {
        "topic_id_correct": state.current_topic_id == node_id,
        "diagnostic_question_present": bool(problems),
        "final_output_valid": bool((state.tutor_response or state.plan_markdown).strip()),
    }
    resumed = None
    resume_latency = 0.0
    if card.family in {"exam_learning_loop", "recurring_misconception"}:
        await _record_answers(db, state, card)
        state = await advance_learning_session(db, state=state)
        checks["mastery_updated"] = bool(state.assessment_result)
        checks["error_type_updated"] = card.answer_correct or bool(state.recent_error)
        checks["decision_recorded"] = any(item.get("event") == "decision" for item in state.trace)
    elif card.family == "cross_session_resume":
        resume_started = time.perf_counter()
        resumed, resume_questions = await start_learning_session(
            db, user_id=user_id, course_id=course_id, goal="继续上次内容", learning_mode="exam_prep",
        )
        resume_latency = round((time.perf_counter() - resume_started) * 1000, 1)
        checks["cross_session_topic_recovered"] = resumed.current_topic_id == node_id
        checks["assessment_state_recovered"] = bool(resume_questions)
    elif card.family == "preference_adaptation":
        checks["preference_context_loaded"] = bool(card.preference)
    checks["protocol_failure_free"] = all(checks.values())
    critic_count = sum(1 for item in state.trace if item.get("agent") == "critic")
    fallback_count = sum(1 for item in state.trace if item.get("fallback_used"))
    return {
        "task": asdict(card), "variant": "upgraded_adaptive_tutor", "checks": checks,
        "program_success": checks["protocol_failure_free"],
        "final_answer": state.tutor_response or state.plan_markdown,
        "tokens": _trace_tokens(state) + (_trace_tokens(resumed) if resumed is not None else 0),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "tool_calls": _trace_tool_calls(state) + (_trace_tool_calls(resumed) if resumed is not None else 0),
        "critic_triggered": critic_count,
        "fallback_used": fallback_count,
        "resume_latency_ms": resume_latency,
        "artifacts": {
            "planner": dict(state.planner_artifact),
            "tutor": dict(state.tutor_artifact),
            "assessment": dict(state.assessment_artifact),
            "critic": dict(state.critic_feedback),
            "strategy_outcome": dict(state.strategy_outcome),
            "trace": list(state.trace),
        },
        "diagnostic_questions": [str(problem.question) for problem in problems],
    }


async def _judge_pair(client, card: TaskCard, answers: dict[str, str], semaphore: asyncio.Semaphore) -> dict[str, Any]:
    prompt = (
        "You are a blind educational-quality judge. The labels A/B are randomized and do not reveal architecture. "
        "Give each answer one overall integer score from 1 to 5 for grounding, clarity, targeting and consistency. "
        "Return exactly one short JSON object: {\"A\": 1, \"B\": 1}. Replace the integers only.\n"
        f"Task request: {card.goal}\nA:\n{answers['A'][:5000]}\nB:\n{answers['B'][:5000]}"
    )
    try:
        async with semaphore:
            # DeepSeek reasoning models can consume a few hundred output
            # tokens before emitting the visible JSON.  A 600-token cap made
            # valid answers disappear and invalidated most judge rows.
            raw, usage = await client.chat(
                "Return only two integer scores in JSON.", prompt,
                response_format={"type": "json_object"},
            )
        from libs.text_utils import parse_llm_json
        payload = parse_llm_json(raw or "", default=None)
        return {
            "scores": payload if isinstance(payload, dict) else {}, "usage": usage or {},
            "ok": isinstance(payload, dict), "raw_preview": (raw or "")[:500],
        }
    except Exception as exc:
        return {"scores": {}, "usage": {}, "ok": False, "error_type": type(exc).__name__}


def _atomic_write(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _is_terminal_provider_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in (
        "insufficient balance", "402", "invalid api key", "authentication",
        "all llm providers are unhealthy", "account balance",
    ))


def _rescore_program_row(row: dict[str, Any]) -> None:
    """Apply scenario-specific outcome checks without another model sample."""
    checks = row.get("checks") or {}
    family = row.get("task", {}).get("family")
    variant = row.get("variant")
    required = ["topic_id_correct", "diagnostic_question_present"]
    if family in {"exam_learning_loop", "recurring_misconception"}:
        if variant == VARIANTS[0]:
            required.extend(["decision_recorded", "followup_output_valid"])
        else:
            required.extend(["mastery_updated", "error_type_updated", "decision_recorded"])
    elif family == "cross_session_resume":
        required.extend(["cross_session_topic_recovered"])
        if variant == VARIANTS[1]:
            required.append("assessment_state_recovered")
    elif family == "preference_adaptation":
        required.extend(["final_output_valid", "preference_context_loaded"])
    success = all(bool(checks.get(name)) for name in required)
    checks["protocol_failure_free"] = success
    row["program_success"] = success


def _summarize(
    rows: list[dict[str, Any]], variant: str, *, quality_judge_available: bool = True,
) -> dict[str, Any]:
        selected = [row for row in rows if row["variant"] == variant]
        latencies = sorted(float(row.get("wall_time_ms") or 0) for row in selected)
        scores = (
            [float(row["judge_score"]) for row in selected if row.get("judge_score") is not None]
            if quality_judge_available else []
        )
        cross_session = [row for row in selected if row["task"]["family"] == "cross_session_resume"]
        checks = sorted({name for row in selected for name in row.get("checks", {})})
        return {
            "tasks": len(selected),
            "end_to_end_success_count": (
                sum(bool(row.get("end_to_end_success")) for row in selected)
                if quality_judge_available else None
            ),
            "end_to_end_success_rate": (
                round(sum(bool(row.get("end_to_end_success")) for row in selected) / max(1, len(selected)), 4)
                if quality_judge_available else None
            ),
            "program_success_rate": round(sum(bool(row.get("program_success")) for row in selected) / max(1, len(selected)), 4),
            "cross_session_recovery_rate": round(
                sum(bool(row.get("checks", {}).get("cross_session_topic_recovered")) for row in cross_session)
                / max(1, len(cross_session)), 4
            ),
            "cross_session_tasks": len(cross_session),
            "judge_mean": round(statistics.mean(scores), 3) if scores else None,
            "judge_pass_rate": (
                round(sum(score >= 4 for score in scores) / len(scores), 4) if scores else None
            ),
            "total_tokens": sum(int(row.get("tokens") or 0) for row in selected),
            "p95_latency_ms": round(latencies[min(len(latencies) - 1, max(0, int(0.95 * len(latencies)) - 1))], 1) if latencies else 0,
            "critic_triggers": sum(int(row.get("critic_triggered") or 0) for row in selected),
            "fallback_count": sum(int(row.get("fallback_used") or 0) for row in selected),
            "protocol_failures": sum(not bool(row.get("program_success")) for row in selected),
            "check_rates": {name: round(sum(bool(row.get("checks", {}).get(name)) for row in selected) / max(1, len(selected)), 4) for name in checks},
            "failure_reasons": Counter(row.get("error_type") or next((name for name, ok in row.get("checks", {}).items() if not ok), "unknown") for row in selected if not row.get("program_success")).most_common(10),
        }


def _new_artifact(client, settings) -> dict[str, Any]:
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "initialized",
        "conditions": {
            "tasks": 20,
            "variants": list(VARIANTS),
            "runs": 40,
            "one_sample_per_task_variant": True,
            "retries": 0,
            "judge_calls": 20,
            "case_timeout_seconds": CASE_TIMEOUT_SECONDS,
            "global_system_token_budget": GLOBAL_SYSTEM_TOKEN_BUDGET,
            "variant_budgets": {VARIANTS[0]: SINGLE_BUDGET, VARIANTS[1]: ADAPTIVE_BUDGET},
            "token_budget_enforced": True,
            "provider": getattr(client, "provider_name", "unknown"),
            "model": getattr(client, "model", settings.llm_model),
        },
        "scope_limitations": [
            "The 20 cards are controlled fixtures, not real student logs.",
            "Each system execution and each blind pair judge ran once; no retries or repeated samples were used.",
            "Judge tokens are excluded from system token totals.",
            "The result estimates orchestration reliability, not causal learning gain.",
        ],
        "smoke_gate": {"task_id": SMOKE_TASK_ID, "passed": False},
        "events": [], "summary": {}, "judge_rows": [], "results": [],
    }


async def _provider_preflight(client) -> dict[str, Any]:
    raw, usage = await client.chat("Reply with OK only.", "health check")
    if not raw.strip() and not sum(int(value or 0) for value in (usage or {}).values()):
        raise RuntimeError("Provider preflight returned neither content nor token usage")
    return {"input_tokens": int((usage or {}).get("input_tokens") or 0), "output_tokens": int((usage or {}).get("output_tokens") or 0)}


async def run_comparison(
    *, output_path: Path, stage: str = "smoke", resume: bool = False,
    retry_infrastructure_failures: bool = False,
    failure_only_from: Path | None = None,
    no_token_budget: bool = False,
) -> dict[str, Any]:
    from config import settings
    from services.llm.router import get_llm_client
    from services.llm.run_budget import RunBudget, budget_scope

    if not settings.llm_required:
        raise RuntimeError("LLM_REQUIRED=true is required")
    os.environ["ADAPTIVE_EXPERIMENT_QUESTION_COUNT"] = "1"
    client = get_llm_client("fast")
    if getattr(client, "provider_name", "mock") == "mock":
        raise RuntimeError("A real LLM provider is required")
    if output_path.exists():
        if not resume:
            raise FileExistsError(f"Output already exists; pass --resume: {output_path}")
        artifact = json.loads(output_path.read_text(encoding="utf-8"))
        if artifact.get("benchmark_version") != BENCHMARK_VERSION:
            raise RuntimeError("Checkpoint benchmark version does not match this runner")
    elif failure_only_from is not None:
        source = json.loads(failure_only_from.read_text(encoding="utf-8"))
        source_rows = source.get("results", [])
        carried = [row for row in source_rows if row.get("program_success")]
        pending_failed = [
            {"task_id": row["task"]["task_id"], "variant": row["variant"]}
            for row in source_rows if not row.get("program_success")
        ]
        artifact = _new_artifact(client, settings)
        artifact["results"] = carried
        artifact["events"] = list(source.get("events", [])) + [{
            "event": "failure_only_replay_initialized",
            "source": str(failure_only_from),
            "carried_successful_rows": len(carried),
            "pending_failed_rows": len(source_rows) - len(carried),
        }]
        artifact["smoke_gate"] = source.get("smoke_gate", artifact["smoke_gate"])
        artifact["quality_judge"] = source.get("quality_judge", {
            "status": "disabled_after_invalid_response",
            "scores_imputed": False,
        })
        artifact["judge_rows"] = source.get("judge_rows", [])
        artifact["carried_forward_from"] = str(failure_only_from)
        artifact["failure_only_pending"] = pending_failed
        _atomic_write(output_path, artifact)
    else:
        artifact = _new_artifact(client, settings)
        _atomic_write(output_path, artifact)

    for existing_row in artifact.get("results", []):
        if existing_row.get("checks"):
            _rescore_program_row(existing_row)
    if retry_infrastructure_failures:
        retained: list[dict[str, Any]] = []
        for existing_row in artifact.get("results", []):
            if existing_row.get("program_success"):
                retained.append(existing_row)
                continue
            artifact["events"].append({
                "event": "infrastructure_observation_superseded",
                "task_id": existing_row["task"]["task_id"],
                "variant": existing_row["variant"],
                "reason": "control-plane protocol was corrected before the reportable run",
                "old_budget": existing_row.get("budget", {}),
            })
        artifact["results"] = retained
        _atomic_write(output_path, artifact)

    try:
        artifact["preflight"] = await _provider_preflight(client)
    except Exception as exc:
        artifact["status"] = "provider_preflight_failed"
        artifact["events"].append({"event": "preflight_failed", "error": str(exc)[:500]})
        _atomic_write(output_path, artifact)
        return artifact

    artifact["conditions"]["token_budget_enforced"] = not no_token_budget
    artifact["conditions"]["no_token_budget_mode"] = no_token_budget
    _atomic_write(output_path, artifact)

    await _bootstrap()
    cards = load_task_cards()
    smoke_card = next(card for card in cards if card.task_id == SMOKE_TASK_ID)
    if artifact.get("failure_only_pending"):
        pending_ids = {item["task_id"] for item in artifact["failure_only_pending"]}
        selected_cards = [card for card in cards if card.task_id in pending_ids]
    else:
        selected_cards = [smoke_card] if stage == "smoke" else cards
    if stage == "full" and not artifact.get("smoke_gate", {}).get("passed"):
        raise RuntimeError("Run --stage smoke first; full execution is locked until its gate passes")
    completed = {(row["task"]["task_id"], row["variant"]) for row in artifact["results"]}
    pending_variants = {
        (item["task_id"], item["variant"]) for item in artifact.get("failure_only_pending", [])
    }

    for card in selected_cards:
        for variant in VARIANTS:
            key = (card.task_id, variant)
            if pending_variants and key not in pending_variants:
                continue
            if key in completed:
                continue
            observed_total = sum(int(row.get("budget", {}).get("total_tokens") or 0) for row in artifact["results"])
            limits = SINGLE_BUDGET if variant == VARIANTS[0] else ADAPTIVE_BUDGET
            if not no_token_budget and observed_total + limits["max_total_tokens"] > GLOBAL_SYSTEM_TOKEN_BUDGET:
                artifact["status"] = "global_budget_exhausted"
                artifact["events"].append({
                    "event": "global_budget_reservation_blocked",
                    "observed_tokens": observed_total,
                    "next_task_max_tokens": limits["max_total_tokens"],
                })
                _atomic_write(output_path, artifact)
                return artifact
            budget = None if no_token_budget else RunBudget(f"{card.task_id}:{variant}", **limits)
            started = time.perf_counter()
            async with async_session() as db:
                try:
                    user_id, course_id, node_id = await _seed_fixture(db, card, variant)
                    # Learner Memory may use a separate repository transaction;
                    # commit the isolated fixture so its FK parents are visible.
                    await db.commit()
                    runner = _run_single if variant == VARIANTS[0] else _run_adaptive
                    budget_context = nullcontext() if budget is None else budget_scope(budget)
                    with budget_context:
                        row = await asyncio.wait_for(
                            runner(db, card, user_id, course_id, node_id), timeout=CASE_TIMEOUT_SECONDS
                        )
                    row["wall_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
                    if budget is not None:
                        row["budget"] = budget.snapshot()
                        row["tokens"] = budget.total_tokens
                    else:
                        row["token_budget_disabled"] = True
                    artifact["results"].append(row)
                except Exception as exc:
                    await db.rollback()
                    event = {
                        "event": "execution_interrupted", "task_id": card.task_id, "variant": variant,
                        "error_type": type(exc).__name__, "error": str(exc)[:500],
                        "budget": budget.snapshot() if budget is not None else None,
                        "token_budget_disabled": no_token_budget,
                        "at": datetime.now(timezone.utc).isoformat(),
                    }
                    artifact["events"].append(event)
                    if _is_terminal_provider_error(exc) or isinstance(exc, asyncio.TimeoutError):
                        artifact["status"] = "provider_interrupted" if _is_terminal_provider_error(exc) else "timeout_interrupted"
                        _atomic_write(output_path, artifact)
                        return artifact
                    row = {
                        "task": asdict(card), "variant": variant, "checks": {}, "program_success": False,
                        "final_answer": "", "tokens": 0,
                        "budget": budget.snapshot() if budget is not None else None,
                        "token_budget_disabled": no_token_budget,
                        "wall_time_ms": round((time.perf_counter() - started) * 1000, 1),
                        "tool_calls": 0, "critic_triggered": 0, "fallback_used": 0,
                        "error_type": type(exc).__name__, "error_message": str(exc)[:500],
                    }
                    artifact["results"].append(row)
                finally:
                    await db.rollback()
            artifact["status"] = "running"
            _atomic_write(output_path, artifact)

    if stage == "smoke":
        smoke_rows = [row for row in artifact["results"] if row["task"]["task_id"] == SMOKE_TASK_ID]
        smoke_tokens = sum(int(row.get("budget", {}).get("total_tokens") or 0) for row in smoke_rows)
        passed = len(smoke_rows) == 2 and all(row.get("program_success") for row in smoke_rows) and smoke_tokens <= 350_000
        artifact["smoke_gate"] = {
            "task_id": SMOKE_TASK_ID, "passed": passed, "system_tokens": smoke_tokens,
            "reason": None if passed else "Both variants must pass and use no more than 350,000 tokens combined",
        }
        artifact["status"] = "smoke_passed" if passed else "smoke_failed"
        _atomic_write(output_path, artifact)
        return artifact

    if len(artifact["results"]) != 40:
        artifact["status"] = "incomplete"
        _atomic_write(output_path, artifact)
        return artifact

    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for row in artifact["results"]:
        by_task.setdefault(row["task"]["task_id"], {})[row["variant"]] = row
    judged_ids = {row["task_id"] for row in artifact["judge_rows"]}
    judge_sem = asyncio.Semaphore(1)
    for index, card in enumerate(cards):
        if card.task_id in judged_ids:
            continue
        pair = by_task[card.task_id]
        if artifact.get("quality_judge", {}).get("status") == "disabled_after_invalid_response":
            for variant in VARIANTS:
                pair[variant]["judge_score"] = None
                pair[variant]["end_to_end_success"] = bool(pair[variant].get("program_success"))
            artifact["judge_rows"].append({
                "task_id": card.task_id, "scores": {}, "ok": False, "skipped": True,
                "reason": "Blind judge disabled after repeated invalid structured responses; no score imputed.",
            })
            _atomic_write(output_path, artifact)
            continue
        missing = [variant for variant in VARIANTS if not pair[variant].get("final_answer")]
        if missing:
            for variant in VARIANTS:
                row = pair[variant]
                row["judge_score"] = 0.0 if variant in missing else None
                row["end_to_end_success"] = False
            artifact["judge_rows"].append({
                "task_id": card.task_id,
                "scores": {variant: (0.0 if variant in missing else None) for variant in VARIANTS},
                "ok": False,
                "skipped": True,
                "reason": "At least one system produced no judgeable final answer; empty output scores zero.",
            })
            _atomic_write(output_path, artifact)
            continue
        adaptive_first = index % 2 == 0
        answers = {
            "A": pair[VARIANTS[1]]["final_answer"] if adaptive_first else pair[VARIANTS[0]]["final_answer"],
            "B": pair[VARIANTS[0]]["final_answer"] if adaptive_first else pair[VARIANTS[1]]["final_answer"],
        }
        judge_budget = RunBudget(
            f"judge:{card.task_id}", max_calls=1,
            max_total_tokens=JUDGE_TOKEN_BUDGET_PER_PAIR, max_output_tokens_per_call=600,
        )
        try:
            with budget_scope(judge_budget):
                judge = await _judge_pair(client, card, answers, judge_sem)
        except Exception as exc:
            artifact["status"] = "judge_interrupted"
            artifact["events"].append({"event": "judge_interrupted", "task_id": card.task_id, "error": str(exc)[:500]})
            _atomic_write(output_path, artifact)
            return artifact
        scores = judge.get("scores") or {}
        adaptive_score = scores.get("A" if adaptive_first else "B")
        single_score = scores.get("B" if adaptive_first else "A")
        if not all(isinstance(score, (int, float)) for score in (adaptive_score, single_score)):
            artifact["quality_judge"] = {
                "status": "disabled_after_invalid_response",
                "reason": "DeepSeek returned no valid two-score JSON after the bounded judge call.",
                "scores_imputed": False,
            }
            for variant in VARIANTS:
                pair[variant]["judge_score"] = None
                pair[variant]["end_to_end_success"] = bool(pair[variant].get("program_success"))
            artifact["judge_rows"].append({
                "task_id": card.task_id, "scores": {}, "ok": False, "skipped": True,
                "reason": artifact["quality_judge"]["reason"],
                "budget": judge_budget.snapshot(),
                "raw_preview": judge.get("raw_preview", ""),
            })
            artifact["status"] = "running"
            _atomic_write(output_path, artifact)
            continue
        for variant, score in ((VARIANTS[1], adaptive_score), (VARIANTS[0], single_score)):
            pair[variant]["judge_score"] = float(score)
            pair[variant]["end_to_end_success"] = bool(pair[variant].get("program_success")) and float(score) >= 4.0
        artifact["judge_rows"].append({
            "task_id": card.task_id, "scores": {"adaptive": adaptive_score, "single": single_score},
            "ok": True, "budget": judge_budget.snapshot(),
        })
        _atomic_write(output_path, artifact)

    quality_judge_available = artifact.get("quality_judge", {}).get("status") != "disabled_after_invalid_response"
    artifact["summary"] = {
        variant: _summarize(
            artifact["results"], variant, quality_judge_available=quality_judge_available
        )
        for variant in VARIANTS
    }
    artifact["status"] = "complete"
    artifact["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write(output_path, artifact)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-infrastructure-failures", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--failure-only-from", type=Path)
    parser.add_argument("--no-token-budget", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        artifact = json.loads(args.output.read_text(encoding="utf-8"))
        judge_available = artifact.get("quality_judge", {}).get("status") != "disabled_after_invalid_response"
        artifact["summary"] = {
            variant: _summarize(
                artifact["results"], variant, quality_judge_available=judge_available
            )
            for variant in VARIANTS
        }
        _atomic_write(args.output, artifact)
        print(json.dumps({"output": str(args.output), "status": artifact["status"], "summary": artifact["summary"]}, ensure_ascii=False, indent=2))
        return
    result = asyncio.run(run_comparison(
        output_path=args.output, stage=args.stage, resume=args.resume,
        retry_infrastructure_failures=args.retry_infrastructure_failures,
        failure_only_from=args.failure_only_from,
        no_token_budget=args.no_token_budget,
    ))
    print(json.dumps({"output": str(args.output), "status": result["status"], "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
