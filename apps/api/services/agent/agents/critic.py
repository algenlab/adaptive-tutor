"""Bounded Critic agent for the AdaptiveTutor blackboard."""

from __future__ import annotations

import json
import os

from sqlalchemy.ext.asyncio import AsyncSession

from services.agent.adaptive_contracts import CriticOutput, parse_structured_output
from services.agent.base import BaseAgent
from services.agent.state import AgentContext


class CriticAgent(BaseAgent):
    name = "critic"
    profile = (
        "You audit a Planner/Tutor learning artifact. Check topic consistency, "
        "course grounding, misconception targeting, preferences, factual conflicts, "
        "and whether the tutor merely repeats the plan. Output strict JSON."
    )
    model_preference = "fast"

    async def execute(self, ctx: AgentContext, db: AsyncSession) -> AgentContext:
        blackboard = ctx.metadata.get("blackboard") or {}
        prompt = (
            "Audit this learning blackboard. Return JSON only with keys: "
            "topic_consistent, evidence_grounded, addresses_error, preference_followed, "
            "factual_conflict, repeats_plan, needs_revision, feedback, confidence.\n"
            f"Persisted topic_id: {blackboard.get('topic_id', '')}\n"
            f"Planner artifact: {json.dumps(blackboard.get('planner') or {}, ensure_ascii=False)}\n"
            f"Tutor artifact: {json.dumps(blackboard.get('tutor') or {}, ensure_ascii=False)}\n"
            f"Recent error: {blackboard.get('recent_error') or 'none'}\n"
            f"Preference: {blackboard.get('preference') or 'unknown'}\n"
            f"Course references: {json.dumps(blackboard.get('course_refs') or [], ensure_ascii=False)}"
        )
        client = self.get_llm_client(ctx)
        kwargs = {"response_format": {"type": "json_object"}}
        if os.getenv("ADAPTIVE_EXPERIMENT_NO_TOKEN_LIMIT", "").lower() not in {"1", "true", "yes"}:
            kwargs["max_tokens"] = 900
        raw, usage = await client.chat(self.profile, prompt, **kwargs)
        ctx.response = raw
        ctx.metadata["critic_usage"] = usage or {}
        parsed, errors = parse_structured_output(raw, CriticOutput)
        if parsed is None:
            ctx.metadata["schema_valid"] = False
            ctx.metadata["critic_errors"] = errors
            ctx.metadata["critic_artifact"] = CriticOutput(
                topic_consistent=True,
                evidence_grounded=bool(blackboard.get("course_refs")),
                addresses_error=bool(blackboard.get("recent_error")),
                preference_followed=True,
                needs_revision=False,
                feedback=["Critic output invalid; kept the bounded first draft."],
                confidence=0.0,
            ).model_dump(mode="json")
        else:
            ctx.metadata["schema_valid"] = True
            ctx.metadata["critic_artifact"] = parsed.model_dump(mode="json")
        return ctx
