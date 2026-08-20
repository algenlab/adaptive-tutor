"""Phase 1 AdaptiveTutor learning-loop service.

The existing chat orchestrator intentionally remains a one-turn intent router.
This service adds an explicit, bounded learning session that composes existing
Planner, Tutor, quiz, and mastery components through Supervisor decisions.
"""

from __future__ import annotations

import uuid
import logging
import re
import os

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from services.agent.agents.evaluator import EvaluatorAgent
from services.agent.agents.critic import CriticAgent
from services.agent.agents.supervisor import SupervisorAgent
from services.agent.adaptive_contracts import (
    PlannerOutput,
    TutorOutput,
    CriticOutput,
    parse_structured_output,
    repair_instruction,
    render_unified_output,
)
from services.agent.context_builder import load_context
from services.agent.kv_store import kv_get, kv_list, kv_set
from services.agent.registry import get_named_agent
from services.agent.state import (
    AgentContext,
    IntentType,
    LearningAction,
    LearningLoopStatus,
    LearningSessionState,
)
from services.agent.turn_pipeline import finalize_token_usage
from services.agent.turn_pipeline import apply_verifier, consume_agent_stream

_NAMESPACE = "adaptive_learning_session"
logger = logging.getLogger(__name__)


def _session_key(session_id: uuid.UUID) -> str:
    return f"session:{session_id}"


async def _load_topic_and_mastery(state: LearningSessionState, db: AsyncSession) -> None:
    """Choose the weakest known content node, then fall back to course order."""
    from models.content import CourseContentTree, INFO_CATEGORIES
    from models.progress import LearningProgress

    progress_result = await db.execute(
        select(LearningProgress, CourseContentTree)
        .outerjoin(CourseContentTree, LearningProgress.content_node_id == CourseContentTree.id)
        .where(
            LearningProgress.user_id == state.user_id,
            LearningProgress.course_id == state.course_id,
        )
        .order_by(LearningProgress.mastery_score.asc())
    )
    progress_rows = progress_result.all()
    for progress, node in progress_rows:
        title = node.title if node is not None and node.title else str(progress.content_node_id or "Course progress")
        state.mastery[title] = float(progress.mastery_score or 0.0)
    selected = next((row for row in progress_rows if row[1] is not None and row[1].content), None)

    if selected is None:
        content_result = await db.execute(
            select(CourseContentTree)
            .where(
                CourseContentTree.course_id == state.course_id,
                CourseContentTree.content.isnot(None),
            )
            .order_by(CourseContentTree.order_index.asc())
        )
        nodes = content_result.scalars().all()
        node = next(
            (candidate for candidate in nodes if candidate.content and candidate.content_category not in INFO_CATEGORIES),
            None,
        )
        if node is None:
            raise ValueError("The course needs uploaded knowledge content before starting an adaptive session")
        state.current_topic_id = node.id
        state.current_topic = node.title or "Current course topic"
        return

    _, node = selected
    state.current_topic_id = node.id
    state.current_topic = node.title or "Current course topic"


async def _save_state(state: LearningSessionState, db: AsyncSession) -> None:
    await kv_set(
        db,
        state.user_id,
        _NAMESPACE,
        _session_key(state.session_id),
        state.to_dict(),
        course_id=state.course_id,
    )
    if state.status == LearningLoopStatus.COMPLETED:
        # A compact episodic summary complements the structured facts above.
        await kv_set(
            db,
            state.user_id,
            "adaptive_learning_episode",
            _session_key(state.session_id),
            {
                "session_id": str(state.session_id),
                "topic_id": str(state.current_topic_id or ""),
                "topic": state.current_topic,
                "goal": state.goal,
                "mastery": state.mastery,
                "recent_error": state.recent_error,
                "strategy_outcome": state.strategy_outcome,
                "what_worked": state.critic_feedback.get("feedback", []),
                "next_action": state.next_action,
            },
            course_id=state.course_id,
        )


async def get_learning_session(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    session_id: uuid.UUID,
) -> LearningSessionState | None:
    payload = await kv_get(
        db,
        user_id,
        _NAMESPACE,
        _session_key(session_id),
        course_id=course_id,
    )
    return LearningSessionState.from_dict(payload) if payload else None


async def get_latest_incomplete_learning_session(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
) -> LearningSessionState | None:
    """Find the latest unfinished session for deterministic cross-session resume."""
    entries = await kv_list(db, user_id, _NAMESPACE, course_id=course_id)
    candidates: list[LearningSessionState] = []
    for entry in entries:
        payload = entry.get("value")
        if not isinstance(payload, dict):
            continue
        try:
            state = LearningSessionState.from_dict(payload)
        except (KeyError, TypeError, ValueError):
            continue
        if state.status != LearningLoopStatus.NEW:
            candidates.append(state)
    return max(candidates, key=lambda item: item.updated_at, default=None)


def _session_prompt(state: LearningSessionState, *, mode: str) -> str:
    exam_context = (
        f"The learner's exam is in {state.days_until_exam} day(s)."
        if state.days_until_exam is not None else "No exam date was supplied."
    )
    mastery_text = ", ".join(f"{topic}: {score:.0%}" for topic, score in state.mastery.items()) or "No prior mastery record yet"
    if mode == "initial_plan":
        return (
            f"Adaptive learning-session goal: {state.goal}\n"
            f"Focus topic: {state.current_topic}\n{exam_context}\n"
            f"Known mastery: {mastery_text}\n"
            "Create a concise, actionable initial plan that starts with the focus topic. "
            "Include one short diagnostic checkpoint after teaching.\n"
            f"Persisted topic_id (must not change): {state.current_topic_id}\n"
            "Return JSON only with keys: focus_topic_id, objectives (array), checkpoint, "
            "evidence_refs (array), plan_markdown (complete natural-language plan)."
        )
    if mode == "replan":
        return (
            f"Revise this adaptive learning plan for goal: {state.goal}\n"
            f"Focus topic: {state.current_topic}\n{exam_context}\n"
            f"Diagnostic evidence: {state.assessment_result}\n"
            f"Previous plan:\n{state.plan_markdown[:3000]}\n"
            "Return the next concrete study actions, prioritizing any remaining weakness.\n"
            f"Persisted topic_id (must not change): {state.current_topic_id}\n"
            "Return JSON only with keys: focus_topic_id, objectives (array), checkpoint, "
            "evidence_refs (array), plan_markdown (complete natural-language plan)."
        )
    return (
        f"Teach {state.current_topic} for this learning goal: {state.goal}\n"
        f"Plan context:\n{state.plan_markdown[:2200]}\n"
        f"Critic feedback to address once:\n{state.critic_feedback.get('feedback', []) if mode == 'critic_revision' else 'none'}\n"
        "Use the retrieved course material, cite it inline, teach one core idea with an example, "
        "and finish by preparing the learner for the diagnostic questions.\n"
        f"Persisted topic_id (must not change): {state.current_topic_id}\n"
        "If the top-3 course snippets are insufficient, use search_content, at most twice. "
        "Return JSON only with keys: topic_id, source_refs, memory_refs, strategy_used, "
        "confidence, answer_markdown (complete teaching answer)."
    )


def _should_run_critic(state: LearningSessionState, ctx: AgentContext) -> bool:
    tutor = state.tutor_artifact or {}
    return bool(
        state.structured_state().mastery < 0.75
        or not tutor.get("source_refs")
        or (ctx.metadata.get("verifier") or {}).get("status") == "failed"
        or tutor.get("topic_id") not in {None, "", str(state.current_topic_id)}
    )


async def _run_critic_once(state: LearningSessionState, db: AsyncSession, tutor_ctx: AgentContext) -> bool:
    """Audit once and signal whether the Tutor should receive one revision turn."""
    if not _should_run_critic(state, tutor_ctx) or state.critic_feedback:
        return False
    critic = get_named_agent("critic")
    if not isinstance(critic, CriticAgent):
        return False
    critic_ctx = AgentContext(
        user_id=state.user_id,
        course_id=state.course_id,
        user_message="Audit the Planner/Tutor artifacts for this learning turn.",
        intent=IntentType.LEARN,
        intent_confidence=1.0,
        scene=tutor_ctx.scene,
        learning_mode=state.learning_mode,
    )
    critic_ctx.metadata["blackboard"] = {
        "topic_id": str(state.current_topic_id or ""),
        "planner": state.planner_artifact,
        "tutor": state.tutor_artifact,
        "recent_error": state.structured_state().recent_error,
        "preference": (tutor_ctx.preferences or {}).get("content_style") or "unknown",
        "course_refs": [doc.get("title") for doc in tutor_ctx.content_docs[:3]],
    }
    critic_ctx = await critic.execute(critic_ctx, db)
    artifact = critic_ctx.metadata.get("critic_artifact") or {}
    state.critic_feedback = artifact
    state.record(
        "critic", "audit_completed", schema_valid=critic_ctx.metadata.get("schema_valid", False),
        needs_revision=bool(artifact.get("needs_revision")), feedback=artifact.get("feedback", [])[:3],
        input_tokens=int((critic_ctx.metadata.get("critic_usage") or {}).get("input_tokens") or 0),
        output_tokens=int((critic_ctx.metadata.get("critic_usage") or {}).get("output_tokens") or 0),
    )
    if artifact.get("needs_revision"):
        return True
    return False


def _parse_specialist_contract(agent_name: str, text: str, state: LearningSessionState):
    model_type = PlannerOutput if agent_name == "planner" else TutorOutput
    parsed, errors = parse_structured_output(text, model_type)
    if parsed is not None and agent_name == "planner":
        expected = str(state.current_topic_id or "")
        if expected and parsed.focus_topic_id != expected:
            parsed = None
            errors = ["focus_topic_id: must match persisted current_topic_id"]
    if parsed is not None and agent_name == "tutor":
        expected = str(state.current_topic_id or "")
        if expected and getattr(parsed, "topic_id", "") and parsed.topic_id != expected:
            parsed = None
            errors = ["topic_id: must match persisted current_topic_id"]
        elif parsed is not None and not parsed.topic_id:
            parsed.topic_id = expected
    return parsed, errors


async def _repair_or_fallback(
    *,
    ctx: AgentContext,
    db: AsyncSession,
    agent,
    state: LearningSessionState,
    agent_name: str,
):
    """Allow exactly one JSON repair; use a bounded single-agent fallback after it."""
    parsed, errors = _parse_specialist_contract(agent_name, ctx.response, state)
    ctx.metadata["schema_valid"] = parsed is not None
    ctx.metadata["repair_count"] = 0
    ctx.metadata["fallback_used"] = False
    if parsed is not None:
        return parsed

    client = agent.get_llm_client(ctx)
    try:
        repaired, _ = await client.chat(
            "Return JSON only. Do not change the supplied topic identity.",
            f"{repair_instruction(agent_name, errors)}\nOriginal output:\n{ctx.response[:6000]}",
        )
        ctx.metadata["repair_count"] = 1
        parsed, repair_errors = _parse_specialist_contract(agent_name, repaired, state)
        if parsed is not None:
            ctx.metadata["schema_valid"] = True
            ctx.metadata["repair_success"] = True
            ctx.response = repaired
            return parsed
        errors = repair_errors
    except Exception as exc:  # repair is a safety net, never the main path
        logger.warning("Structured %s repair failed: %s", agent_name, exc)

    # A single direct tutor call is the production safety fallback.  It is
    # deliberately not sent through the multi-agent loop, preventing retries.
    ctx.metadata["fallback_used"] = True
    try:
        fallback_ctx = AgentContext(
            user_id=state.user_id,
            course_id=state.course_id,
            user_message=(
                f"Teach {state.current_topic} directly for this goal: {state.goal}. "
                "Give a concise, grounded explanation and one example."
            ),
            intent=IntentType.LEARN,
            intent_confidence=1.0,
            scene=ctx.scene,
            learning_mode=state.learning_mode,
        )
        fallback_ctx.metadata["adaptive_session"] = True
        fallback_agent = get_named_agent("tutor")
        fallback_ctx = await load_context(fallback_ctx, db)
        fallback_ctx = await fallback_agent.execute(fallback_ctx, db)
        finalize_token_usage(fallback_ctx, fallback_agent)
        ctx.input_tokens += fallback_ctx.input_tokens
        ctx.output_tokens += fallback_ctx.output_tokens
        ctx.total_tokens = ctx.input_tokens + ctx.output_tokens
        if agent_name == "planner":
            return PlannerOutput(
                focus_topic_id=str(state.current_topic_id or ""),
                actions=["先学习当前主题的核心概念", "完成一次诊断练习"],
                checkpoint="完成诊断题后根据结果调整计划",
                evidence_used=[state.current_topic],
            )
        return TutorOutput(
            explanation=fallback_ctx.response or "请先复习当前主题的核心概念。",
            steps=[],
            example="",
            memory_used=[state.current_topic],
        )
    except Exception as exc:
        logger.warning("Single-agent fallback failed: %s", exc)
        if agent_name == "planner":
            return PlannerOutput(
                focus_topic_id=str(state.current_topic_id or ""),
                actions=["先学习当前主题的核心概念", "完成一次诊断练习"],
                checkpoint="完成诊断题后根据结果调整计划",
            )
        return TutorOutput(explanation="请先复习当前主题的核心概念并完成一道练习题。")


async def _run_specialist(
    state: LearningSessionState,
    db: AsyncSession,
    *,
    agent_name: str,
    mode: str,
) -> AgentContext:
    """Run Planner or Tutor with shared session state injected in a normal AgentContext."""
    agent = get_named_agent(agent_name)
    intent = IntentType.PLAN if agent_name == "planner" else IntentType.LEARN
    ctx = AgentContext(
        user_id=state.user_id,
        course_id=state.course_id,
        user_message=_session_prompt(state, mode=mode),
        intent=intent,
        intent_confidence=1.0,
        scene="exam_prep" if state.learning_mode == "exam_prep" else "study_session",
        learning_mode=state.learning_mode,
    )
    ctx.metadata["learning_session_state"] = state.to_dict()
    ctx.metadata["adaptive_session"] = True
    ctx.metadata["structured_output"] = True
    experiment_output_limit = os.getenv("ADAPTIVE_EXPERIMENT_MAX_OUTPUT_TOKENS")
    try:
        ctx.metadata["max_output_tokens"] = (
            int(experiment_output_limit) if experiment_output_limit is not None else 1400
        )
    except ValueError:
        ctx.metadata["max_output_tokens"] = 1400
    # A bounded benchmark may set this to 0 when a provider endpoint does not
    # support native tool calls reliably. Production defaults remain 3.
    if os.getenv("ADAPTIVE_EXPERIMENT_REACT_ITERATIONS") is not None:
        try:
            ctx.metadata["react_max_iterations"] = max(
                0, min(3, int(os.getenv("ADAPTIVE_EXPERIMENT_REACT_ITERATIONS", "3")))
            )
        except ValueError:
            pass
    ctx.metadata["route_reason"] = next(
        (item.get("reason") for item in reversed(state.trace) if item.get("event") == "decision"),
        "deterministic_state_route",
    )
    try:
        from services.agent.skills import select_skills_for_state
        ctx.metadata["adaptive_skills"] = select_skills_for_state(
            mastery=state.structured_state().mastery,
            error_type=state.structured_state().recent_error,
            preference=None,
            phase="remediate" if mode in {"remediate", "critic_revision"} else "teach",
            effective_strategies=[state.strategy_outcome.get("strategy")] if state.strategy_outcome.get("strategy") else [],
        )
    except (ImportError, TypeError, ValueError):
        ctx.metadata["adaptive_skills"] = []
    ctx = await load_context(ctx, db)
    # Planner and Tutor both inherit ReActMixin.  Running stream() here is
    # intentional: direct execute() bypasses tools, verifier, and tool trace.
    try:
        ctx = await consume_agent_stream(ctx, agent, db)
        ctx = await apply_verifier(ctx, agent)
    except Exception as exc:
        ctx.response = ""
        ctx.metadata["agent_error"] = type(exc).__name__
        state.record(agent_name, "agent_failed", error_type=type(exc).__name__)
    finalize_token_usage(ctx, agent)
    parsed = await _repair_or_fallback(
        ctx=ctx, db=db, agent=agent, state=state, agent_name=agent_name,
    )
    ctx.metadata["contract_model"] = parsed
    if isinstance(parsed, PlannerOutput):
        ctx.response = render_unified_output(plan=parsed)
        state.planner_artifact = parsed.model_dump(mode="json")
        state.plan_markdown = parsed.plan_markdown or ctx.response
    elif isinstance(parsed, TutorOutput):
        ctx.response = render_unified_output(tutor=parsed)
        state.tutor_artifact = parsed.model_dump(mode="json")
        state.tutor_response = ctx.response
        state.strategy_outcome = {
            "strategy": parsed.strategy_used,
            "accuracy_before": state.structured_state().mastery,
            "confidence": parsed.confidence,
        }
    state.record(
        agent_name,
        f"{mode}_completed",
        tokens=ctx.total_tokens,
        content_refs=[doc.get("title") for doc in ctx.content_docs[:3]],
        topic_id=str(state.current_topic_id or ""),
        route_reason=ctx.metadata.get("route_reason"),
        schema_valid=ctx.metadata.get("schema_valid", False),
        repair_count=ctx.metadata.get("repair_count", 0),
        fallback_used=ctx.metadata.get("fallback_used", False),
        tool_calls=[
            {"tool": call.get("tool"), "iteration": call.get("iteration")}
            for call in ctx.tool_calls[:3]
        ],
        strategy_used=(
            parsed.strategy_used if isinstance(parsed, TutorOutput) else state.active_strategy
        ),
    )
    return ctx


async def _run_until_assessment(
    state: LearningSessionState,
    db: AsyncSession,
) -> tuple[LearningSessionState, list]:
    """Run initial Planner -> Tutor -> Evaluator setup and stop for learner answers."""
    supervisor = get_named_agent("supervisor")
    evaluator = get_named_agent("evaluator")
    if not isinstance(supervisor, SupervisorAgent) or not isinstance(evaluator, EvaluatorAgent):
        raise RuntimeError("Adaptive learning agents are not registered correctly")

    problems: list = []
    while True:
        decision = await supervisor.decide_with_llm(state, db)
        state.active_strategy = decision.strategy
        state.record(supervisor.name, "decision", **decision.to_dict())
        if decision.next_action == LearningAction.PLANNER:
            ctx = await _run_specialist(state, db, agent_name="planner", mode=decision.mode)
            state.plan_markdown = ctx.response
            planner = get_named_agent("planner")
            save_plan = getattr(planner, "_save_plan", None)
            if callable(save_plan):
                await save_plan(ctx, db)
            state.status = LearningLoopStatus.PLANNED
        elif decision.next_action == LearningAction.TUTOR:
            ctx = await _run_specialist(state, db, agent_name="tutor", mode=decision.mode)
            state.tutor_response = ctx.response
            state.critic_feedback = {}
            if await _run_critic_once(state, db, ctx):
                revision = await _run_specialist(state, db, agent_name="tutor", mode="critic_revision")
                state.tutor_response = revision.response
                state.record("critic", "revision_completed")
            state.status = LearningLoopStatus.TAUGHT
        elif decision.next_action == LearningAction.EVALUATOR:
            problems = await evaluator.create_assessment(state, db)
            break
        elif decision.next_action == LearningAction.WAIT_FOR_ANSWERS:
            break
        else:
            raise RuntimeError(f"Unexpected initial learning-loop action: {decision.next_action.value}")
    await _save_state(state, db)
    return state, problems


async def start_learning_session(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    goal: str,
    days_until_exam: int | None = None,
    learning_mode: str = "exam_prep",
) -> tuple[LearningSessionState, list]:
    """Create a bounded learning session through planning, teaching, and assessment setup."""
    resume_requested = bool(re.search(r"(?:继续|上次|恢复|resume|continue)", goal or "", re.IGNORECASE))
    if resume_requested:
        previous = await get_latest_incomplete_learning_session(
            db, user_id=user_id, course_id=course_id,
        )
        if previous is not None:
            resumed = LearningSessionState(
                session_id=uuid.uuid4(),
                user_id=user_id,
                course_id=course_id,
                goal=goal,
                days_until_exam=days_until_exam if days_until_exam is not None else previous.days_until_exam,
                learning_mode=learning_mode or previous.learning_mode,
                current_topic=previous.current_topic,
                current_topic_id=previous.current_topic_id,
                mastery=dict(previous.mastery),
                recent_errors=list(previous.recent_errors),
                recent_error=previous.recent_error,
                plan_markdown=previous.plan_markdown,
                tutor_response=previous.tutor_response,
                status=(LearningLoopStatus.PLANNED if previous.status == LearningLoopStatus.COMPLETED else previous.status),
                trace=list(previous.trace),
                planner_artifact=dict(previous.planner_artifact),
                tutor_artifact=dict(previous.tutor_artifact),
                strategy_outcome=dict(previous.strategy_outcome),
                active_strategy=previous.active_strategy,
            )
            resumed.record(
                "supervisor", "session_resumed",
                topic_id=str(resumed.current_topic_id or ""),
                mastery=resumed.mastery,
                source_session_id=str(previous.session_id),
            )
            await _save_state(resumed, db)
            if previous.status == LearningLoopStatus.AWAITING_ASSESSMENT and previous.assessment_problem_ids:
                from models.practice import PracticeProblem
                result = await db.execute(
                    select(PracticeProblem).where(
                        PracticeProblem.id.in_(previous.assessment_problem_ids),
                    )
                )
                problems = list(result.scalars().all())
                resumed.assessment_problem_ids = list(previous.assessment_problem_ids)
                resumed.status = LearningLoopStatus.AWAITING_ASSESSMENT
                await _save_state(resumed, db)
                return resumed, problems
            return await _run_until_assessment(resumed, db)

    state = LearningSessionState(
        session_id=uuid.uuid4(),
        user_id=user_id,
        course_id=course_id,
        goal=goal,
        days_until_exam=days_until_exam,
        learning_mode=learning_mode,
    )
    # Preserve the learner's stated goal in the durable profile before the
    # first Planner/Tutor call.  This makes a later "continue studying" turn
    # meaningful even if the first chat session has ended.
    from services.learner_profile import refresh_learner_profile
    profile = await refresh_learner_profile(
        db,
        user_id=user_id,
        course_id=course_id,
        session_goal=goal,
        days_until_exam=days_until_exam,
    )
    await _load_topic_and_mastery(state, db)
    state.record(
        "supervisor",
        "session_started",
        topic=state.current_topic,
        mastery=state.mastery,
        learner_profile_schema=profile.get("schema_version"),
    )
    return await _run_until_assessment(state, db)


async def advance_learning_session(
    db: AsyncSession,
    *,
    state: LearningSessionState,
) -> LearningSessionState:
    """Evaluate submitted answers, optionally remediate, then persist a revised plan."""
    if state.status != LearningLoopStatus.AWAITING_ASSESSMENT:
        raise ValueError("This learning session is not awaiting diagnostic answers")

    supervisor = get_named_agent("supervisor")
    evaluator = get_named_agent("evaluator")
    if not isinstance(supervisor, SupervisorAgent) or not isinstance(evaluator, EvaluatorAgent):
        raise RuntimeError("Adaptive learning agents are not registered correctly")

    evaluation = await evaluator.evaluate(state, db)
    if state.strategy_outcome.get("strategy"):
        from services.agent.skills import strategy_outcome
        state.strategy_outcome = strategy_outcome(
            strategy=state.strategy_outcome["strategy"],
            accuracy_before=float(state.strategy_outcome.get("accuracy_before") or state.structured_state().mastery),
            accuracy_after=float(evaluation.get("accuracy") or 0.0),
        )
    analysis = await evaluator.analyze_misconception(
        state, evaluation, db,
    )
    analysis_usage = analysis.pop("_usage", {}) if isinstance(analysis, dict) else {}
    state.assessment_artifact["misconception_analysis"] = analysis
    if state.assessment_artifact.get("misconception_analysis"):
        state.recent_error = str(
            state.assessment_artifact["misconception_analysis"].get("error_type") or state.recent_error or ""
        ) or state.recent_error
    state.record(evaluator.name, "evaluation_summary", summary=evaluator.format_evaluation(evaluation))
    state.record(
        evaluator.name,
        "misconception_analysis",
        **state.assessment_artifact.get("misconception_analysis", {}),
        input_tokens=int((analysis_usage or {}).get("input_tokens") or 0),
        output_tokens=int((analysis_usage or {}).get("output_tokens") or 0),
    )

    while True:
        decision = await supervisor.decide_with_llm(state, db)
        state.active_strategy = decision.strategy
        state.record(supervisor.name, "decision", **decision.to_dict())
        if decision.next_action == LearningAction.TUTOR:
            ctx = await _run_specialist(state, db, agent_name="tutor", mode=decision.mode)
            state.tutor_response = ctx.response
            state.remediation_attempts += 1
            state.critic_feedback = {}
            if await _run_critic_once(state, db, ctx):
                revision = await _run_specialist(state, db, agent_name="tutor", mode="critic_revision")
                state.tutor_response = revision.response
                state.record("critic", "revision_completed")
            state.status = LearningLoopStatus.REMEDIATED
        elif decision.next_action == LearningAction.PLANNER:
            ctx = await _run_specialist(state, db, agent_name="planner", mode=decision.mode)
            state.plan_markdown = ctx.response
            planner = get_named_agent("planner")
            save_plan = getattr(planner, "_save_plan", None)
            if callable(save_plan):
                await save_plan(ctx, db)
            state.status = LearningLoopStatus.REPLANNED
        elif decision.next_action == LearningAction.COMPLETE:
            state.status = LearningLoopStatus.COMPLETED
            state.record(supervisor.name, "session_completed")
            break
        else:
            raise RuntimeError(f"Unexpected follow-up learning-loop action: {decision.next_action.value}")
    await _save_state(state, db)
    return state
