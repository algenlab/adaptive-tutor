"""Phase 1 API for explicit Supervisor-driven adaptive learning sessions."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from libs.exceptions import NotFoundError
from models.user import User
from schemas.adaptive_session import StartAdaptiveSessionRequest
from services.agent.learning_loop import (
    advance_learning_session,
    get_learning_session,
    start_learning_session,
)
from services.auth.dependency import get_current_user
from services.course_access import get_course_or_404
from services.llm.readiness import ensure_llm_ready

router = APIRouter()


def _problem_payload(problem) -> dict:
    """Return learner-safe questions; correct answers remain server-side."""
    return {
        "id": str(problem.id),
        "question_type": problem.question_type,
        "question": problem.question,
        "options": problem.options,
        "order_index": problem.order_index,
        "difficulty_layer": problem.difficulty_layer,
        "problem_metadata": problem.problem_metadata,
    }


def _session_payload(state, *, problems: list | None = None) -> dict:
    payload = {
        "session_id": str(state.session_id),
        "status": state.status.value,
        "current_topic": state.current_topic,
        "plan": state.plan_markdown,
        "teaching": state.tutor_response,
        "assessment": state.assessment_result or None,
        "assessment_problem_ids": [str(problem_id) for problem_id in state.assessment_problem_ids],
        "trace": state.trace,
    }
    if problems is not None:
        payload["questions"] = [_problem_payload(problem) for problem in problems]
        payload["next_step"] = "Submit each question through /api/quiz/submit, then call this session's /advance endpoint."
    return payload


@router.post("/start", status_code=201, summary="Start an adaptive learning session")
async def start_adaptive_session(
    body: StartAdaptiveSessionRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Run Supervisor -> Planner -> Tutor -> Evaluator setup, then return diagnostic questions."""
    await get_course_or_404(db, body.course_id, user_id=user.id)
    await ensure_llm_ready("Adaptive learning session")
    state, problems = await start_learning_session(
        db,
        user_id=user.id,
        course_id=body.course_id,
        goal=body.goal,
        days_until_exam=body.days_until_exam,
        learning_mode=body.learning_mode,
    )
    return _session_payload(state, problems=problems)


@router.get("/{session_id}", summary="Get an adaptive learning session")
async def get_adaptive_session(
    session_id: uuid.UUID,
    course_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_course_or_404(db, course_id, user_id=user.id)
    state = await get_learning_session(db, user_id=user.id, course_id=course_id, session_id=session_id)
    if state is None:
        raise NotFoundError("Adaptive learning session", session_id)
    return _session_payload(state)


@router.post("/{session_id}/advance", summary="Evaluate answers and advance an adaptive learning session")
async def advance_adaptive_session(
    session_id: uuid.UUID,
    course_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Read real Quiz results, then route through Evaluator and Supervisor follow-up."""
    await get_course_or_404(db, course_id, user_id=user.id)
    await ensure_llm_ready("Adaptive learning session follow-up")
    state = await get_learning_session(db, user_id=user.id, course_id=course_id, session_id=session_id)
    if state is None:
        raise NotFoundError("Adaptive learning session", session_id)
    state = await advance_learning_session(db, state=state)
    return _session_payload(state)
