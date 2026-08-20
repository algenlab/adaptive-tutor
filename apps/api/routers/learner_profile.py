"""Read and refresh the Phase 2 persistent Learner Profile."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.user import User
from services.auth.dependency import get_current_user
from services.course_access import get_course_or_404
from services.learner_profile import load_learner_profile, refresh_learner_profile

router = APIRouter()


@router.get("/{course_id}", summary="Get the durable learner profile for a course")
async def get_learner_profile(
    course_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_course_or_404(db, course_id, user_id=user.id)
    return {"profile": await load_learner_profile(db, user_id=user.id, course_id=course_id)}


@router.post("/{course_id}/refresh", summary="Rebuild learner profile from persisted learning evidence")
async def refresh_profile(
    course_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_course_or_404(db, course_id, user_id=user.id)
    return {"profile": await refresh_learner_profile(db, user_id=user.id, course_id=course_id)}
