"""Contracts and deterministic guardrails for the AdaptiveTutor blackboard."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from libs.text_utils import parse_llm_json


class PersistedLearningState(BaseModel):
    course_id: str
    topic_id: str
    topic_title: str
    mastery: float = Field(ge=0.0, le=1.0)
    recent_error: str | None = None
    session_status: str
    next_action: Literal["plan", "teach", "assess", "remediate", "advance", "complete"]


class PlannerOutput(BaseModel):
    """Planner artifact: machine-control fields plus the complete plan."""

    focus_topic_id: str
    objectives: list[str] = Field(default_factory=list, max_length=6)
    actions: list[str] = Field(default_factory=list, max_length=6)
    checkpoint: str = ""
    evidence_refs: list[str] = Field(default_factory=list, max_length=8)
    evidence_used: list[str] = Field(default_factory=list, max_length=8)
    plan_markdown: str = ""

    @model_validator(mode="after")
    def require_control_content(self):
        if not self.objectives and not self.actions:
            raise ValueError("planner needs objectives or actions")
        return self


class TutorOutput(BaseModel):
    """Tutor artifact. The learner sees answer_markdown, not raw JSON."""

    topic_id: str = ""
    source_refs: list[str] = Field(default_factory=list, max_length=8)
    memory_refs: list[str] = Field(default_factory=list, max_length=8)
    strategy_used: str = "direct_explanation"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    answer_markdown: str = ""
    explanation: str = ""
    steps: list[str] = Field(default_factory=list, max_length=3)
    example: str = ""
    memory_used: list[str] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def require_answer(self):
        if not (self.answer_markdown.strip() or self.explanation.strip()):
            raise ValueError("tutor needs answer_markdown or explanation")
        return self


class DiagnosticQuestion(BaseModel):
    question: str = Field(min_length=1)
    type: Literal["short_answer", "multiple_choice", "true_false"] = "short_answer"

    @field_validator("question")
    @classmethod
    def no_answer_leak(cls, value: str) -> str:
        lowered = value.lower()
        forbidden = ("正确答案", "答案是", "answer:", "解答：", "answer key")
        if any(marker in lowered for marker in forbidden):
            raise ValueError("diagnostic question contains an answer marker")
        return value


class EvaluatorOutput(BaseModel):
    topic_id: str
    questions: list[DiagnosticQuestion] = Field(min_length=1, max_length=3)


class MisconceptionAnalysis(BaseModel):
    error_type: str
    misconception: str
    recommended_remediation: str


class CriticOutput(BaseModel):
    topic_consistent: bool
    evidence_grounded: bool
    addresses_error: bool
    preference_followed: bool
    factual_conflict: bool = False
    repeats_plan: bool = False
    needs_revision: bool = False
    feedback: list[str] = Field(default_factory=list, max_length=6)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class RouteDecision(BaseModel):
    route: list[Literal["planner", "tutor", "evaluator"]]
    reason: str
    strategy: str = "direct_explanation"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


def parse_structured_output(text: str, model: type[BaseModel]) -> tuple[BaseModel | None, list[str]]:
    try:
        payload = parse_llm_json(text, default=None)
        if not isinstance(payload, dict):
            return None, ["json_not_object"]
        return model.model_validate(payload), []
    except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
        if isinstance(exc, ValidationError):
            return None, [
                ".".join(str(item) for item in err.get("loc", ())) + ": " + str(err.get("msg", "invalid"))
                for err in exc.errors()
            ][:8]
        return None, [type(exc).__name__]


def deterministic_route(
    *,
    request_kind: str,
    session_resumed: bool = False,
    mastery: float = 1.0,
    assessment_accuracy: float | None = None,
    remediation_attempts: int = 0,
) -> RouteDecision:
    """Return the hard FSM route for entry/terminal states."""
    kind = (request_kind or "").lower()
    if kind in {"simple_explanation", "preference_only"}:
        return RouteDecision(route=["tutor"], reason=f"{kind}_does_not_need_planning_or_assessment")
    if kind in {"new_exam_goal", "exam_goal", "new_goal"}:
        return RouteDecision(route=["planner", "tutor", "evaluator"], reason="new_goal_requires_plan_teach_assess")
    if assessment_accuracy is not None:
        if assessment_accuracy < 0.67 and remediation_attempts == 0:
            return RouteDecision(route=["tutor", "evaluator"], reason="assessment_failed_requires_bounded_remediation")
        return RouteDecision(route=["planner"], reason="assessment_passed_or_remediation_already_used")
    if session_resumed and mastery < 0.67:
        return RouteDecision(route=["tutor", "evaluator"], reason="resumed_low_mastery_requires_diagnosis")
    if session_resumed:
        return RouteDecision(route=["tutor"], reason="resumed_session_uses_current_topic_context")
    return RouteDecision(route=["tutor"], reason="default_tutoring_route")


def repair_instruction(agent: str, errors: list[str]) -> str:
    joined = "; ".join(errors[:6]) or "schema_invalid"
    return (
        f"The {agent} artifact failed validation: {joined}. Return JSON only. "
        "Preserve the program-supplied topic identity and do not invent answers, routes, or state."
    )


def render_unified_output(
    *,
    plan: PlannerOutput | None = None,
    tutor: TutorOutput | None = None,
    evaluator: EvaluatorOutput | None = None,
) -> str:
    sections: list[str] = []
    if plan:
        text = plan.plan_markdown.strip() or "\n".join(
            f"{i}. {item}" for i, item in enumerate(plan.actions or plan.objectives, 1)
        )
        sections.append("学习计划\n" + text)
    if tutor:
        body = ["讲解", tutor.answer_markdown.strip() or tutor.explanation]
        if tutor.steps:
            body.append("步骤\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(tutor.steps, 1)))
        if tutor.example:
            body.append("例子\n" + tutor.example)
        if tutor.source_refs:
            body.append("课程依据：" + ", ".join(tutor.source_refs[:4]))
        sections.append("\n".join(body))
    if evaluator:
        sections.append("诊断题\n" + "\n".join(
            f"{i}. {item.question}" for i, item in enumerate(evaluator.questions, 1)
        ))
    return "\n\n".join(sections).strip()


def bounded_profile_slice(profile: dict[str, Any] | None, *, max_mastery: int = 3, max_errors: int = 3) -> dict[str, Any]:
    profile = profile or {}
    return {
        "goals": profile.get("goals") or {},
        "mastery": list(profile.get("mastery") or [])[:max_mastery],
        "misconceptions": list(profile.get("misconceptions") or [])[:max_errors],
        "preferences": dict(list((profile.get("preferences") or {}).items())[:6]),
        "latest_assessment": profile.get("latest_assessment"),
    }
