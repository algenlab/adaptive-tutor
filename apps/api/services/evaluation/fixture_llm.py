"""Deterministic, offline LLM fixture for AdaptiveTutor protocol smoke tests.

This client never opens a network connection.  Unlike the generic application
mock, it returns schema-valid artifacts for Planner, Tutor, Supervisor, Critic,
quiz extraction and blind-judge calls.  It is deliberately limited to testing
control flow and persistence; its outputs are not educational-quality evidence.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import re
from typing import AsyncIterator, Iterator

from services.llm.base_client import LLMClient


_UUID_RE = re.compile(
    r"(?:topic_id(?:\s*\(must not change\))?|topic_id)\s*(?:is|=|:)\s*"
    r"([0-9a-fA-F-]{36})",
    re.IGNORECASE,
)


class ProtocolFixtureLLMClient(LLMClient):
    """Return deterministic schema-valid responses without using an API."""

    provider_name = "protocol_fixture"
    model = "offline-deterministic-v1"

    def __init__(self) -> None:
        super().__init__()
        self.call_trace: list[dict] = []

    @staticmethod
    def _tokens(text: str) -> int:
        return max(1, len(text) // 4)

    @staticmethod
    def _topic_id(text: str) -> str:
        match = _UUID_RE.search(text)
        return match.group(1) if match else "00000000-0000-0000-0000-000000000000"

    @staticmethod
    def _topic(text: str) -> str:
        for pattern in (
            r"Focus topic:\s*([^\n]+)",
            r"Teach\s+(.+?)\s+for this learning goal",
            r"topic=([^,.\n]+)",
            r"##\s+([^\n]+)",
        ):
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return "current topic"

    def _response(self, system_prompt: str, user_message: str) -> str:
        combined = f"{system_prompt}\n{user_message}"
        lowered = combined.lower()
        topic_id = self._topic_id(combined)
        topic = self._topic(user_message)
        error_match = re.search(
            r"current unresolved issue is:\s*(.+?)(?:\.|\n)", combined, re.IGNORECASE
        ) or re.search(
            r"Student's Recurring Error Patterns.*?\n-\s*(.+?):\s*\d+\s+errors",
            combined,
            re.IGNORECASE | re.DOTALL,
        )
        relevant_error = error_match.group(1).strip() if error_match else "conceptual confusion"

        if "health check" in lowered or "reply with ok only" in lowered:
            return "OK"

        if "blind educational-quality judge" in lowered or "two integer scores" in lowered:
            return json.dumps({"A": 4, "B": 4})

        if "expert educator creating practice questions" in lowered:
            return json.dumps([{
                "question_type": "short_answer",
                "question": f"Explain the key distinction in {topic} and give one counterexample.",
                "options": None,
                "correct_answer": "A correct explanation states the distinction and a valid counterexample.",
                "explanation": "The response is graded against the course distinction and counterexample.",
                "difficulty_layer": 2,
                "problem_metadata": {
                    "core_concept": topic,
                    "bloom_level": "analyze",
                    "potential_traps": ["confusing the nearby concept"],
                    "layer_justification": "Requires explanation and transfer.",
                    "skill_focus": "concept discrimination",
                    "source_section": topic,
                },
            }], ensure_ascii=False)

        if "constrained learning supervisor" in lowered:
            allowed_match = re.search(r"Allowed next_agent values:\s*(\[[^\n]+\])", combined)
            allowed = ["planner"]
            if allowed_match:
                try:
                    allowed = json.loads(allowed_match.group(1).replace("'", '"'))
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass
            next_agent = allowed[0]
            return json.dumps({
                "next_agent": next_agent,
                "mode": "remediate" if next_agent == "tutor" else "replan",
                "strategy": "worked_example",
                "reason": "The deterministic fixture selected an allowed action.",
                "confidence": 0.9,
            })

        if "audit this learning blackboard" in lowered:
            return json.dumps({
                "topic_consistent": True,
                "evidence_grounded": True,
                "addresses_error": True,
                "preference_followed": True,
                "factual_conflict": False,
                "repeats_plan": False,
                "needs_revision": False,
                "feedback": [],
                "confidence": 0.95,
            })

        if "analyze why the learner likely missed" in lowered:
            return json.dumps({
                "error_type": "conceptual",
                "misconception": f"The learner confuses the defining distinction in {topic}.",
                "recommended_remediation": "Use a worked counterexample and ask the learner to compare cases.",
            }, ensure_ascii=False)

        if "focus_topic_id" in lowered or "study planner" in lowered:
            return json.dumps({
                "focus_topic_id": topic_id,
                "objectives": [f"Explain the defining distinction in {topic}", "Apply it to a counterexample"],
                "checkpoint": "Explain the distinction without looking at the notes.",
                "evidence_refs": [f"course:{topic}", "mastery:fixture"],
                "plan_markdown": (
                    f"Today, review the definition of {topic}.\n"
                    "1. Compare it with the nearest confusing concept.\n"
                    "2. Work through one counterexample.\n"
                    "3. Finish with a short diagnostic explanation."
                ),
            }, ensure_ascii=False)

        # Single-Agent and Tutor artifacts share a compatible envelope.  The
        # extra question key is harmless to TutorOutput and required by the
        # Single-Agent smoke path.
        return json.dumps({
            "topic_id": topic_id,
            "source_refs": ["course_definition", f"fixed_course:{topic}"],
            "memory_refs": [relevant_error],
            "strategy_used": "worked_example",
            "next_action": "remediate",
            "confidence": 0.9,
            "answer_markdown": (
                f"{topic} should be identified by its defining relationship, not by a surface keyword. "
                "Start with the course definition, compare one positive case with one counterexample, "
                "and explain which condition changes the conclusion. This worked comparison targets the "
                "recorded conceptual confusion and leaves the final diagnostic for the learner to solve. "
                f"[Source: course_definition_{topic}]"
            ),
            "question": f"Explain the defining distinction in {topic} and give one counterexample.",
        }, ensure_ascii=False)

    async def chat(
        self,
        system_prompt: str,
        user_message: str,
        images: list[dict] | None = None,
        **kwargs,
    ) -> tuple[str, dict]:
        content = self._response(system_prompt, user_message)
        usage = {
            "input_tokens": self._tokens(system_prompt + user_message),
            "output_tokens": self._tokens(content),
        }
        self._last_usage = usage
        self.call_trace.append({
            "method": "chat",
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "response_kind": "json" if content.lstrip().startswith(("{", "[")) else "text",
        })
        self.mark_healthy()
        return content, usage

    async def stream_chat(
        self,
        system_prompt: str,
        user_message: str,
        images: list[dict] | None = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        content, _usage = await self.chat(system_prompt, user_message, images=images, **kwargs)
        yield content

    async def extract(self, system_prompt: str, user_message: str) -> tuple[str, dict]:
        return await self.chat(system_prompt, user_message)


@contextmanager
def install_protocol_fixture(client: ProtocolFixtureLLMClient | None = None) -> Iterator[ProtocolFixtureLLMClient]:
    """Temporarily route every agent tier to the offline fixture client."""
    from services.llm import router

    fixture = client or ProtocolFixtureLLMClient()
    previous = router._registry
    registry = router.ProviderRegistry()
    registry.register("protocol_fixture", fixture, primary=True)
    for hint in ("small", "large", "fast", "standard", "frontier"):
        registry.register_variant(hint, fixture)
    router._registry = registry
    try:
        yield fixture
    finally:
        router._registry = previous
