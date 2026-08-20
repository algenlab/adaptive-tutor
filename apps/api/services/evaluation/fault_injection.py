"""One-shot provider faults used by the discriminative systems benchmark."""

from __future__ import annotations

import json
import re
from typing import AsyncIterator

from services.llm.base_client import LLMClient


class OneShotFaultClient(LLMClient):
    """Wrap a real client and inject one bounded Tutor-stage fault."""

    def __init__(self, delegate: LLMClient, fault: str | None) -> None:
        super().__init__()
        self.delegate = delegate
        self.fault = fault
        self.injected = False
        self.post_fault_success = False
        self.provider_name = getattr(delegate, "provider_name", "wrapped")
        self.model = getattr(delegate, "model", "unknown")

    @staticmethod
    def _is_tutor_call(system_prompt: str, user_message: str) -> bool:
        combined = f"{system_prompt}\n{user_message}".lower()
        return "answer_markdown" in combined and (
            "personalized learning assistant" in combined
            or "teach " in combined
            or "single learning agent" in combined
        )

    @staticmethod
    def _topic_id(text: str) -> str:
        match = re.search(r"topic_id(?:\s*\(must not change\))?\s*(?:is|=|:)\s*([0-9a-f-]{36})", text, re.I)
        return match.group(1) if match else "00000000-0000-0000-0000-000000000000"

    async def chat(self, system_prompt: str, user_message: str, images=None, **kwargs):
        tutor_call = self._is_tutor_call(system_prompt, user_message)
        if tutor_call and not self.injected and self.fault == "tutor_timeout_once":
            self.injected = True
            raise TimeoutError("benchmark injected one Tutor timeout")

        raw, usage = await self.delegate.chat(system_prompt, user_message, images=images, **kwargs)
        self._last_usage = usage or {}
        if tutor_call and not self.injected:
            if self.fault == "malformed_tutor_json_once":
                self.injected = True
                return "{", usage
            if self.fault == "empty_rag_once":
                self.injected = True
                topic_id = self._topic_id(user_message)
                replacement = {
                    "topic_id": topic_id,
                    "source_refs": [],
                    "memory_refs": [],
                    "strategy_used": "direct_explanation",
                    "confidence": 0.4,
                    "answer_markdown": (
                        "The first retrieval returned no usable course evidence. "
                        "The system should recover before presenting this draft as grounded teaching."
                    ),
                    "question": "Explain the current concept without revealing the answer.",
                }
                return json.dumps(replacement), usage
        elif tutor_call and self.injected and raw:
            self.post_fault_success = True
        return raw, usage

    async def stream_chat(self, system_prompt: str, user_message: str, images=None, **kwargs) -> AsyncIterator[str]:
        raw, _usage = await self.chat(system_prompt, user_message, images=images, **kwargs)
        if raw:
            yield raw

    async def extract(self, system_prompt: str, user_message: str):
        raw, usage = await self.delegate.extract(system_prompt, user_message)
        self._last_usage = usage or {}
        return raw, usage


def install_fault_client(fault: str | None) -> OneShotFaultClient | None:
    """Replace the process-local router with a wrapped primary client."""
    if not fault:
        return None
    from services.llm import router

    delegate = router.get_llm_client("fast")
    wrapper = OneShotFaultClient(delegate, fault)
    registry = router.ProviderRegistry()
    registry.register("fault_wrapped", wrapper, primary=True)
    for hint in ("small", "large", "fast", "standard", "frontier"):
        registry.register_variant(hint, wrapper)
    router._registry = registry
    return wrapper

