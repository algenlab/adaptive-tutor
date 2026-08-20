"""Hybrid Supervisor: deterministic FSM guardrails plus bounded LLM choice."""

from __future__ import annotations

import json
import logging
import os

from sqlalchemy.ext.asyncio import AsyncSession

from services.agent.base import BaseAgent
from services.agent.adaptive_contracts import deterministic_route
from services.agent.state import (
    AgentContext,
    LearningAction,
    LearningLoopStatus,
    LearningSessionState,
    SupervisorDecision,
)

logger = logging.getLogger(__name__)


class SupervisorAgent(BaseAgent):
    """Choose the next specialist using deterministic, explainable learning rules.

    Phase 1 intentionally avoids a fourth LLM call just to route work. The rules
    make decisions reproducible and leave token budget for teaching and planning.
    """

    name = "supervisor"
    profile = "You coordinate a bounded personalized learning session."
    max_llm_decisions = 4

    def route_from_context(
        self,
        *,
        request_kind: str,
        session_resumed: bool = False,
        mastery: float = 1.0,
        assessment_accuracy: float | None = None,
        remediation_attempts: int = 0,
    ):
        """Route from program-owned state; this path never asks an LLM to route."""
        return deterministic_route(
            request_kind=request_kind,
            session_resumed=session_resumed,
            mastery=mastery,
            assessment_accuracy=assessment_accuracy,
            remediation_attempts=remediation_attempts,
        )

    def decide(self, state: LearningSessionState) -> SupervisorDecision:
        if state.status == LearningLoopStatus.NEW:
            state.next_action = "plan"
            return SupervisorDecision(
                LearningAction.PLANNER,
                "A new goal needs an initial study plan before teaching begins.",
                "initial_plan",
            )
        if state.status == LearningLoopStatus.PLANNED:
            state.next_action = "teach"
            return SupervisorDecision(
                LearningAction.TUTOR,
                "The plan identified the current topic; teach it with grounded course context.",
                "initial_teach",
            )
        if state.status == LearningLoopStatus.TAUGHT:
            state.next_action = "assess"
            return SupervisorDecision(
                LearningAction.EVALUATOR,
                "Teaching is complete; collect diagnostic evidence before choosing the next action.",
                "create_assessment",
            )
        if state.status == LearningLoopStatus.AWAITING_ASSESSMENT:
            state.next_action = "assess"
            return SupervisorDecision(
                LearningAction.WAIT_FOR_ANSWERS,
                "The learner must submit the generated diagnostic questions before evaluation.",
            )
        if state.status == LearningLoopStatus.EVALUATED:
            accuracy = float(state.assessment_result.get("accuracy") or 0.0)
            from services.agent.supervisor_policy import remediation_accuracy_threshold
            threshold = remediation_accuracy_threshold()
            if accuracy < threshold and state.remediation_attempts == 0:
                state.next_action = "remediate"
                return SupervisorDecision(
                    LearningAction.TUTOR,
                    (
                        f"Diagnostic accuracy is below the benchmark-calibrated "
                        f"{threshold:.0%} remediation threshold, so remediate the identified misconception once."
                    ),
                    "remediate",
                )
            state.next_action = "advance"
            return SupervisorDecision(
                LearningAction.PLANNER,
                "Use the diagnostic evidence to update the remaining learning plan.",
                "replan",
            )
        if state.status == LearningLoopStatus.REMEDIATED:
            state.next_action = "advance"
            return SupervisorDecision(
                LearningAction.PLANNER,
                "A remediation turn finished; update the plan with the remaining weak areas.",
                "replan",
            )
        if state.status == LearningLoopStatus.REPLANNED:
            state.next_action = "complete"
            return SupervisorDecision(
                LearningAction.COMPLETE,
                "The session has a revised plan and a recorded evaluation result.",
            )
        state.next_action = "complete"
        return SupervisorDecision(LearningAction.COMPLETE, "The learning session is already complete.")

    async def decide_with_llm(self, state: LearningSessionState, db: AsyncSession) -> SupervisorDecision:
        """Ask the model only where the FSM permits a choice.

        The LLM can select a specialist strategy, but it cannot create a new
        route, skip a quiz, mutate state, or exceed the loop budget.
        """
        base = self.decide(state)
        if state.status not in {LearningLoopStatus.EVALUATED, LearningLoopStatus.REMEDIATED}:
            return base
        state.agent_loop_count += 1
        if state.agent_loop_count > self.max_llm_decisions:
            return base

        from services.agent.supervisor_policy import remediation_accuracy_threshold
        accuracy = float(state.assessment_result.get("accuracy") or 0.0)
        threshold = remediation_accuracy_threshold()
        if state.status == LearningLoopStatus.REMEDIATED:
            allowed = ["planner"]
        elif accuracy < threshold and state.remediation_attempts == 0:
            allowed = ["tutor"]
        else:
            allowed = ["planner", "tutor"]

        prompt = (
            "You are a constrained learning Supervisor. Choose exactly one next_agent "
            "from the allowed list. Return JSON only with next_agent, mode, strategy, "
            "reason, confidence. Never choose evaluator before real answers are submitted.\n"
            f"Allowed next_agent values: {allowed}\n"
            f"Status: {state.status.value}; topic_id: {state.current_topic_id}; "
            f"topic: {state.current_topic}; mastery: {state.structured_state().mastery:.2f}; "
            f"assessment: {json.dumps(state.assessment_result, ensure_ascii=False)}\n"
            f"Recent error: {state.structured_state().recent_error or 'none'}\n"
            "Choose a teaching strategy such as worked_example, analogy, "
            "socratic_questioning, direct_explanation, or spaced_retrieval."
        )
        try:
            client = self.get_llm_client()
            kwargs = {"response_format": {"type": "json_object"}}
            if os.getenv("ADAPTIVE_EXPERIMENT_NO_TOKEN_LIMIT", "").lower() not in {"1", "true", "yes"}:
                kwargs["max_tokens"] = 500
            raw, _usage = await client.chat(self.profile, prompt, **kwargs)
            from libs.text_utils import parse_llm_json
            payload = parse_llm_json(raw, default=None)
            if not isinstance(payload, dict) or payload.get("next_agent") not in allowed:
                raise ValueError("supervisor returned an unallowed action")
            confidence = max(0.0, min(1.0, float(payload.get("confidence") or 0.0)))
            action = LearningAction(str(payload["next_agent"]))
            mode = str(payload.get("mode") or ("remediate" if action == LearningAction.TUTOR else "replan"))
            strategy = str(payload.get("strategy") or "direct_explanation")
            reason = str(payload.get("reason") or "LLM selected an allowed action")
            state.record(
                self.name,
                "llm_decision",
                input_tokens=int((_usage or {}).get("input_tokens") or 0),
                output_tokens=int((_usage or {}).get("output_tokens") or 0),
                allowed_actions=allowed,
            )
            return SupervisorDecision(action, reason, mode, strategy, confidence)
        except Exception as exc:
            logger.warning("Hybrid Supervisor fallback to FSM: %s", exc)
            return base

    async def execute(self, ctx: AgentContext, db: AsyncSession) -> AgentContext:
        """Expose a decision through the regular agent contract when needed."""
        raw_state = ctx.metadata.get("learning_session_state")
        if not isinstance(raw_state, dict):
            raise ValueError("learning_session_state is required for SupervisorAgent")
        decision = self.decide(LearningSessionState.from_dict(raw_state))
        ctx.metadata["supervisor_decision"] = decision.to_dict()
        ctx.response = decision.reason
        return ctx
