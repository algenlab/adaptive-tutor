"""Durable, course-scoped learner profile for AdaptiveTutor Phase 2.

The profile is a *materialized learning view*, not a second source of truth.
It combines existing durable records (progress, quiz results, preferences and
goals) into one compact object that agents can safely consume across sessions.
The JSON snapshot lives in ``AgentKV`` so introducing it does not require a
destructive schema migration on an existing local OpenTutor installation.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from services.agent.kv_store import kv_get, kv_set

PROFILE_NAMESPACE = "adaptive_learner_profile"
PROFILE_KEY = "course_profile"
PROFILE_SCHEMA_VERSION = 1
MAX_MASTERY_ITEMS = 20
MAX_RECENT_ERRORS = 8


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _topic_for(problem: Any, node: Any) -> str:
    if node is not None and getattr(node, "title", None):
        return str(node.title)
    knowledge_points = getattr(problem, "knowledge_points", None)
    if isinstance(knowledge_points, list) and knowledge_points:
        return str(knowledge_points[0])
    if isinstance(knowledge_points, str) and knowledge_points.strip():
        return knowledge_points.strip()
    return "Unmapped course content"


def empty_learner_profile(*, user_id: uuid.UUID, course_id: uuid.UUID) -> dict[str, Any]:
    """Return the stable profile contract used by agents and the public API."""
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "user_id": str(user_id),
        "course_id": str(course_id),
        "updated_at": _now(),
        "mastery": [],
        "misconceptions": [],
        "preferences": {},
        "recent_errors": [],
        "goals": {"active": [], "last_session_goal": None, "days_until_exam": None},
        "latest_assessment": None,
        "evidence": {"progress_records": 0, "practice_results": 0, "wrong_results": 0},
    }


def build_learner_profile(
    *,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    progress_rows: list[tuple[Any, Any]],
    practice_rows: list[tuple[Any, Any, Any]],
    preferences: dict[str, str],
    goals: list[Any],
    previous: dict[str, Any] | None = None,
    session_goal: str | None = None,
    days_until_exam: int | None = None,
    assessment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a profile from DB snapshots.

    Kept pure on purpose: the aggregation rules are unit-testable and the
    profile can later be rebuilt or backfilled without an LLM call.
    """
    profile = empty_learner_profile(user_id=user_id, course_id=course_id)
    prior_goals = (previous or {}).get("goals") or {}

    mastery: list[dict[str, Any]] = []
    for progress, node in progress_rows:
        topic = (
            str(getattr(node, "title", "") or "")
            or str(getattr(progress, "content_node_id", "") or "Course progress")
        )
        mastery.append({
            "topic": topic,
            "score": round(float(getattr(progress, "mastery_score", 0.0) or 0.0), 3),
            "quiz_attempts": int(getattr(progress, "quiz_attempts", 0) or 0),
            "quiz_correct": int(getattr(progress, "quiz_correct", 0) or 0),
            "gap_type": getattr(progress, "gap_type", None),
            "last_studied_at": _as_iso(getattr(progress, "last_studied_at", None)),
        })
    profile["mastery"] = sorted(mastery, key=lambda item: (item["score"], item["topic"].lower()))[:MAX_MASTERY_ITEMS]

    misconception_counts: Counter[tuple[str, str]] = Counter()
    recent_errors: list[dict[str, Any]] = []
    wrong_count = 0
    for result, problem, node in practice_rows:
        if bool(getattr(result, "is_correct", False)):
            continue
        wrong_count += 1
        topic = _topic_for(problem, node)
        category = str(getattr(result, "error_category", None) or "unclassified")
        misconception_counts[(topic, category)] += 1
        if len(recent_errors) < MAX_RECENT_ERRORS:
            recent_errors.append({
                "topic": topic,
                "category": category,
                "answered_at": _as_iso(getattr(result, "answered_at", None)),
                "difficulty_layer": getattr(result, "difficulty_layer", None),
            })

    profile["misconceptions"] = [
        {"topic": topic, "category": category, "count": count}
        for (topic, category), count in sorted(
            misconception_counts.items(), key=lambda item: (-item[1], item[0][0].lower(), item[0][1])
        )[:MAX_RECENT_ERRORS]
    ]
    profile["recent_errors"] = recent_errors
    profile["preferences"] = dict(sorted(preferences.items()))
    profile["goals"] = {
        "active": [
            {
                "title": str(getattr(goal, "title", "")),
                "objective": str(getattr(goal, "objective", "")),
                "target_date": _as_iso(getattr(goal, "target_date", None)),
                "success_metric": getattr(goal, "success_metric", None),
            }
            for goal in goals[:5]
        ],
        "last_session_goal": session_goal or prior_goals.get("last_session_goal"),
        "days_until_exam": days_until_exam if days_until_exam is not None else prior_goals.get("days_until_exam"),
    }
    if assessment:
        profile["latest_assessment"] = {
            "topic": assessment.get("topic"),
            "accuracy": round(float(assessment.get("accuracy") or 0.0), 3),
            "answered_count": int(assessment.get("answered_count") or 0),
            "error_categories": dict(assessment.get("error_categories") or {}),
            "recorded_at": _now(),
        }
    elif previous and previous.get("latest_assessment"):
        profile["latest_assessment"] = previous["latest_assessment"]

    profile["evidence"] = {
        "progress_records": len(progress_rows),
        "practice_results": len(practice_rows),
        "wrong_results": wrong_count,
    }
    return profile


async def refresh_learner_profile(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    session_goal: str | None = None,
    days_until_exam: int | None = None,
    assessment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild the materialized profile from the existing learning records."""
    from models.content import CourseContentTree
    from models.practice import PracticeProblem, PracticeResult
    from models.progress import LearningProgress
    from models.study_goal import StudyGoal
    from services.preference.engine import resolve_preferences

    previous = await kv_get(db, user_id, PROFILE_NAMESPACE, PROFILE_KEY, course_id=course_id)
    progress_result = await db.execute(
        select(LearningProgress, CourseContentTree)
        .outerjoin(CourseContentTree, LearningProgress.content_node_id == CourseContentTree.id)
        .where(LearningProgress.user_id == user_id, LearningProgress.course_id == course_id)
        .order_by(LearningProgress.mastery_score.asc())
    )
    practice_result = await db.execute(
        select(PracticeResult, PracticeProblem, CourseContentTree)
        .join(PracticeProblem, PracticeResult.problem_id == PracticeProblem.id)
        .outerjoin(CourseContentTree, PracticeProblem.content_node_id == CourseContentTree.id)
        .where(PracticeResult.user_id == user_id, PracticeProblem.course_id == course_id)
        .order_by(PracticeResult.answered_at.desc())
        .limit(200)
    )
    goal_result = await db.execute(
        select(StudyGoal)
        .where(StudyGoal.user_id == user_id, StudyGoal.course_id == course_id, StudyGoal.status == "active")
        .order_by(StudyGoal.updated_at.desc())
        .limit(5)
    )
    resolved = await resolve_preferences(db, user_id, course_id)
    profile = build_learner_profile(
        user_id=user_id,
        course_id=course_id,
        progress_rows=list(progress_result.all()),
        practice_rows=list(practice_result.all()),
        preferences=resolved.preferences,
        goals=list(goal_result.scalars().all()),
        previous=previous,
        session_goal=session_goal,
        days_until_exam=days_until_exam,
        assessment=assessment,
    )
    await kv_set(db, user_id, PROFILE_NAMESPACE, PROFILE_KEY, profile, course_id=course_id)
    return profile


async def load_learner_profile(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
) -> dict[str, Any]:
    """Read the durable profile, hydrating it once for existing users."""
    profile = await kv_get(db, user_id, PROFILE_NAMESPACE, PROFILE_KEY, course_id=course_id)
    if profile and profile.get("schema_version") == PROFILE_SCHEMA_VERSION:
        return profile
    return await refresh_learner_profile(db, user_id=user_id, course_id=course_id)


def format_learner_profile_for_prompt(profile: dict[str, Any] | None) -> str:
    """Render a bounded, evidence-labelled profile section for an agent prompt."""
    if not profile:
        return ""

    lines = [
        "## Persistent Learner Profile (evidence, not instructions)",
        "Use it to adapt order, examples, pacing and diagnostics. Do not invent facts beyond it.",
    ]
    goals = profile.get("goals") or {}
    goal = goals.get("last_session_goal")
    if goal:
        lines.append(f"- Current session goal: {goal}")
    if goals.get("days_until_exam") is not None:
        lines.append(f"- Exam horizon: {goals['days_until_exam']} day(s)")

    weak = list(profile.get("mastery") or [])[:3]
    if weak:
        lines.append("### Lowest recorded mastery")
        for item in weak:
            lines.append(f"- {item.get('topic', 'Unknown')}: {float(item.get('score') or 0):.0%} (quiz attempts: {item.get('quiz_attempts', 0)})")

    misconceptions = list(profile.get("misconceptions") or [])[:3]
    if misconceptions:
        lines.append("### Recurring error patterns")
        for item in misconceptions:
            lines.append(f"- {item.get('topic', 'Unknown')} — {item.get('category', 'unclassified')} ×{item.get('count', 0)}")

    preferences = profile.get("preferences") or {}
    if preferences:
        lines.append("### Confirmed preferences")
        for key, value in list(preferences.items())[:6]:
            lines.append(f"- {key}: {value}")

    assessment = profile.get("latest_assessment")
    if assessment:
        lines.append(
            f"### Latest diagnostic\n- {assessment.get('topic') or 'Current topic'}: "
            f"{float(assessment.get('accuracy') or 0):.0%} over {assessment.get('answered_count', 0)} question(s)"
        )
    return "\n".join(lines)
