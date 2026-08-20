"""Request schemas for the Phase 1 adaptive learning-loop API."""

import uuid

from pydantic import BaseModel, Field


class StartAdaptiveSessionRequest(BaseModel):
    course_id: uuid.UUID
    goal: str = Field(..., min_length=8, max_length=2000)
    days_until_exam: int | None = Field(default=None, ge=1, le=365)
    learning_mode: str = Field(default="exam_prep", pattern="^(course_following|self_paced|exam_prep|maintenance)$")
