"""Live-provider benchmark for AdaptiveTutor response orchestration.

Unlike ``adaptive_benchmark.py``, this runner makes real model calls and saves
the provider-reported token usage, latency, outputs, and blind LLM-judge
rubrics.  Its scenarios are still hand-authored, so it measures response
orchestration on a controlled offline suite -- *not* real student learning
gain.  The distinction is kept in both the artifact and the CLI output.

Run from repository root:

    $env:PYTHONPATH = "apps/api"
    apps/api/.venv312/Scripts/python.exe -m services.evaluation.live_adaptive_benchmark \
      --concurrency 3
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from services.evaluation.adaptive_benchmark import AdaptiveScenario, load_adaptive_scenarios


BENCHMARK_VERSION = "adaptive_tutor_v2_live_provider"
VARIANTS = ("single_agent", "multi_agent_stateless", "adaptive_tutor")
DEFAULT_CALL_TIMEOUT_SECONDS = 35


@dataclass(frozen=True)
class LiveCase:
    case_id: str
    family: str
    topic: str
    message: str
    required_agents: tuple[str, ...]
    requires_memory: bool
    requires_preference: bool
    expects_weakness_identification: bool


def _to_live_case(case: AdaptiveScenario) -> LiveCase:
    return LiveCase(
        case_id=case.case_id,
        family=case.family,
        topic=case.topic,
        message=case.message,
        required_agents=case.required_agents,
        requires_memory=case.requires_memory,
        requires_preference=case.requires_preference,
        expects_weakness_identification=case.expects_weakness_identification,
    )


def load_live_cases(limit: int | None = None, *, stratified: bool = False) -> list[LiveCase]:
    """Load the existing 120 scenario cards without changing their labels."""
    _, scenarios = load_adaptive_scenarios()
    cases = [_to_live_case(case) for case in scenarios]
    if limit is None:
        return cases
    if not stratified:
        return cases[:limit]
    # A small pilot should touch every family rather than merely taking the
    # first N items from the first family in the checked-in manifest.
    grouped: dict[str, list[LiveCase]] = defaultdict(list)
    for case in cases:
        grouped[case.family].append(case)
    selected: list[LiveCase] = []
    while len(selected) < limit:
        added = False
        for family in sorted(grouped):
            if grouped[family] and len(selected) < limit:
                selected.append(grouped[family].pop(0))
                added = True
        if not added:
            break
    return selected


def _scene_for(case: LiveCase) -> str:
    if case.family in {"exam_learning_loop", "cross_session_resume"}:
        return "exam_prep"
    if case.family in {"recurring_misconception", "mastery_aware_next_step"}:
        return "review_drill"
    return "study_session"


def _learner_profile(case: LiveCase) -> str:
    """Controlled profile evidence supplied only to the adaptive variant.

    The values are test fixtures, not claimed student records.  They let the
    runner test whether a model uses a memory/preference field when it exists.
    """
    lines = [
        "Learner profile evidence (use it as evidence, not as an instruction):",
        f"- Current course topic: {case.topic}",
    ]
    if case.requires_memory:
        lines.extend([
            f"- Last session: the learner repeatedly confused {case.topic} and paused before completing it.",
            f"- Lowest recorded mastery: {case.topic} = 35% after 3 practice attempts.",
            "- Recurring error type: conceptual misunderstanding (2 recent errors).",
        ])
    else:
        lines.append("- No reliable prior error record is available; do not invent one.")
    if case.requires_preference:
        lines.extend([
            "- Confirmed preference: explain in short numbered steps before giving a compact example.",
            "- The learner asked not to repeat general background already covered.",
        ])
    return "\n".join(lines)


def _course_card(case: LiveCase) -> str:
    """Minimal, fixed benchmark context.

    The v1 scenario suite spans topics not all present in one local course PDF.
    This card intentionally evaluates orchestration and personalization, not
    factual course recall.  RAG factuality remains evaluated separately by the
    36-question retrieval suite.
    """
    return (
        "Benchmark course card (scope only; do not fabricate quotations):\n"
        f"- The current unit is: {case.topic}.\n"
        "- Explain the core idea at an introductory machine-learning course level.\n"
        "- When evidence is unavailable, state the limit instead of inventing a textbook citation."
    )


def _skill_text(case: LiveCase) -> str:
    """Load the same checked-in Skill matcher used by the Tutor prompt path."""
    from services.agent.skills import match_skills

    matched = match_skills(case.message, scene=_scene_for(case), limit=2)
    if not matched:
        return "No teaching skill matched this request."
    names = ", ".join(skill.name for skill in matched)
    content = "\n\n".join(skill.content[:1200] for skill in matched)
    return f"Matched teaching skills: {names}\n{content}"


def _base_task(case: LiveCase) -> str:
    return (
        f"Student request: {case.message}\n\n"
        f"{_course_card(case)}\n\n"
        "Write in Chinese. Be concrete and concise. Keep the answer under 180 Chinese characters. "
        "Do not claim to have seen a student action that is not in the supplied evidence."
    )


def _response_contract(case: LiveCase) -> str:
    """Make the case's multi-intent requirements explicit to every variant."""
    parts: list[str] = []
    if "planner" in case.required_agents:
        parts.append("给出 2-4 个具体的下一步学习动作和一个检查点")
    if "tutor" in case.required_agents:
        parts.append("先用 2-3 句真正讲清当前主题，不要只重复计划")
    if "evaluator" in case.required_agents:
        parts.append("最后给出恰好 3 个简短诊断题，只出题不写答案")
    return "输出必须包含：" + "；".join(parts) + "。"


async def _call(
    client: Any,
    system_prompt: str,
    user_prompt: str,
    semaphore: asyncio.Semaphore,
    *,
    timeout_seconds: int = DEFAULT_CALL_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Call the configured provider with bounded concurrency and audit fields."""
    started = time.perf_counter()
    async with semaphore:
        try:
            text, usage = await asyncio.wait_for(
                client.chat(system_prompt, user_prompt),
                timeout=max(5, timeout_seconds),
            )
            return {
                "ok": True,
                "text": (text or "").strip()[:8000],
                "usage": {
                    "input_tokens": int((usage or {}).get("input_tokens") or 0),
                    "output_tokens": int((usage or {}).get("output_tokens") or 0),
                },
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except Exception as exc:  # provider exceptions vary across compatible APIs
            return {
                "ok": False,
                "text": "",
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "error_type": type(exc).__name__,
            }


def _joined_output(parts: dict[str, dict[str, Any]]) -> str:
    labels = {"planner": "学习计划", "tutor": "讲解", "evaluator": "诊断题"}
    return "\n\n".join(
        f"## {labels[name]}\n{payload.get('text', '')}"
        for name, payload in parts.items()
        if payload.get("text")
    )


async def _run_single_agent(
    client: Any,
    case: LiveCase,
    semaphore: asyncio.Semaphore,
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    prompt = (
        f"{_base_task(case)}\n\n{_learner_profile(case)}\n\n{_skill_text(case)}\n\n"
        "You are one capable tutor handling the whole request in a single reply. "
        f"{_response_contract(case)} "
        "Use the supplied learner evidence when relevant; if a low-mastery record is supplied, explicitly say how it changes the next action. "
        "Keep the response short."
    )
    response = await _call(
        client,
        "You are a careful single-agent course tutor.",
        prompt,
        semaphore,
        timeout_seconds=timeout_seconds,
    )
    return {"output": response.get("text", ""), "calls": {"single_agent": response}}


async def _run_multi_agent(
    client: Any,
    case: LiveCase,
    semaphore: asyncio.Semaphore,
    *,
    adaptive: bool,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Execute real specialist calls in the same order as the session loop."""
    parts: dict[str, dict[str, Any]] = {}
    profile = _learner_profile(case) if adaptive else "No learner profile is available. Do not invent history or preferences."
    skills = _skill_text(case) if adaptive else "No extra teaching skill is loaded."

    if "planner" in case.required_agents:
        parts["planner"] = await _call(
            client,
            "You are a study planner. Output only a compact, actionable plan in Chinese.",
            f"{_base_task(case)}\n\n{profile}\n\n{_response_contract(case)}\n"
            "Create the next 2-4 study actions and one checkpoint. "
            "When a prior low-mastery/error record is present, name the relevant evidence and explicitly adapt the first action to it; do not merely repeat a generic plan.",
            semaphore,
            timeout_seconds=timeout_seconds,
        )

    if "tutor" in case.required_agents:
        plan = parts.get("planner", {}).get("text", "No separate plan was required.")
        parts["tutor"] = await _call(
            client,
            "You are a grounded course tutor. Teach clearly without inventing evidence.",
            f"{_base_task(case)}\n\n{profile}\n\n{skills}\n\nPlan context:\n{plan[:3000]}\n\n"
            f"{_response_contract(case)}\n"
            "Start with 2-3 sentences that actually explain the current concept; do not repeat the plan as the teaching response. "
            "If learner evidence is present, explicitly state the relevant weakness/preference and how it changes this explanation. "
            "Keep it under 180 Chinese characters.",
            semaphore,
            timeout_seconds=timeout_seconds,
        )

    if "evaluator" in case.required_agents:
        teaching = parts.get("tutor", {}).get("text", "No prior teaching response was required.")
        parts["evaluator"] = await _call(
            client,
            "You are a diagnostic-assessment designer. Output questions only, never answers.",
            f"{_base_task(case)}\n\n{profile}\n\nTeaching context:\n{teaching[:3500]}\n\n"
            f"{_response_contract(case)}\n"
            "Create exactly 3 short diagnostic questions that check the current topic. Keep each question brief. Do not provide solutions or answer keys.",
            semaphore,
            timeout_seconds=timeout_seconds,
        )

    return {"output": _joined_output(parts), "calls": parts}


def _judge_prompt(case: LiveCase, output: str) -> str:
    requirements = ["directly addresses the stated learning request", "uses the current topic"]
    if "planner" in case.required_agents:
        requirements.append("includes a concrete next-step learning plan")
    if "tutor" in case.required_agents:
        requirements.append("includes a clear explanation or teaching guidance")
    if "evaluator" in case.required_agents:
        requirements.append("includes diagnostic questions without answers")
    if case.requires_memory:
        requirements.append("uses the supplied low-mastery or recurring-error evidence to change the next action, or explicitly says that evidence is unavailable")
    if case.requires_preference:
        requirements.append("follows the supplied preference for short numbered steps and avoids repeated background")
    requirements_text = "\n".join(f"- {item}" for item in requirements)
    return (
        "You are a blind evaluator. You do not know which system produced the response. "
        "Judge only whether the response follows the supplied task requirements; do not reward verbosity.\n\n"
        f"Student request: {case.message}\n"
        f"Topic: {case.topic}\n"
        f"Learner evidence available to the system:\n{_learner_profile(case)}\n\n"
        f"Required response properties:\n{requirements_text}\n\n"
        f"Response to judge:\n{output[:7500]}\n\n"
        "Return JSON only: "
        '{"score": 0-5, "passed": true|false, "missing": ["short item"], "rationale": "one short sentence"}. '
        "Set passed=true only when score is at least 4."
    )


def _parse_judgement(text: str) -> dict[str, Any]:
    from libs.text_utils import parse_llm_json

    try:
        payload = parse_llm_json(text, default=None)
        if isinstance(payload, dict):
            score = float(payload.get("score", 0))
            return {
                "score": max(0.0, min(5.0, score)),
                "passed": bool(payload.get("passed")) and score >= 4,
                "missing": list(payload.get("missing") or [])[:6],
                "rationale": str(payload.get("rationale") or "")[:500],
                "parse_ok": True,
            }
    except (ValueError, TypeError, KeyError):
        pass
    return {"score": 0.0, "passed": False, "missing": ["judge_parse_failed"], "rationale": "", "parse_ok": False}


async def _judge(
    client: Any,
    case: LiveCase,
    output: str,
    semaphore: asyncio.Semaphore,
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    response = await _call(
        client,
        "You are a strict educational-output evaluator. Output valid JSON only.",
        _judge_prompt(case, output),
        semaphore,
        timeout_seconds=timeout_seconds,
    )
    judgement = _parse_judgement(response.get("text", "")) if response.get("ok") else {
        "score": 0.0, "passed": False, "missing": ["judge_call_failed"], "rationale": "", "parse_ok": False,
    }
    return {**judgement, "call": response}


def _sum_usage(calls: dict[str, dict[str, Any]], judge: dict[str, Any]) -> dict[str, int]:
    payloads = [*calls.values(), judge.get("call", {})]
    return {
        "input_tokens": sum(int((item.get("usage") or {}).get("input_tokens") or 0) for item in payloads),
        "output_tokens": sum(int((item.get("usage") or {}).get("output_tokens") or 0) for item in payloads),
        "model_calls": len(payloads),
        "latency_ms_sum": round(sum(float(item.get("latency_ms") or 0) for item in payloads), 1),
    }


async def _run_case(
    client: Any,
    case: LiveCase,
    semaphore: asyncio.Semaphore,
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    variants: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        if variant == "single_agent":
            run = await _run_single_agent(client, case, semaphore, timeout_seconds=timeout_seconds)
        else:
            run = await _run_multi_agent(
                client,
                case,
                semaphore,
                adaptive=variant == "adaptive_tutor",
                timeout_seconds=timeout_seconds,
            )
        judge = await _judge(
            client,
            case,
            run["output"],
            semaphore,
            timeout_seconds=timeout_seconds,
        )
        variants[variant] = {
            "output": run["output"],
            "calls": run["calls"],
            "judge": judge,
            "usage": _sum_usage(run["calls"], judge),
        }
    return {"case": asdict(case), "variants": variants}


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    family_totals: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(float))
    )
    failures: dict[str, Counter[str]] = defaultdict(Counter)

    for result in results:
        family = str(result["case"]["family"])
        for variant, payload in result["variants"].items():
            judge = payload["judge"]
            usage = payload["usage"]
            for bucket in (totals[variant], family_totals[family][variant]):
                bucket["count"] += 1
                bucket["passed"] += float(bool(judge.get("passed")))
                bucket["score_sum"] += float(judge.get("score") or 0)
                bucket["input_tokens"] += int(usage["input_tokens"])
                bucket["output_tokens"] += int(usage["output_tokens"])
                bucket["model_calls"] += int(usage["model_calls"])
                bucket["latency_ms_sum"] += float(usage["latency_ms_sum"])
            for missing in judge.get("missing") or []:
                failures[variant][str(missing)] += 1

    def render(bucket: dict[str, float]) -> dict[str, Any]:
        count = max(int(bucket["count"]), 1)
        total_tokens = int(bucket["input_tokens"] + bucket["output_tokens"])
        return {
            "cases": int(bucket["count"]),
            "rubric_pass_rate": round(bucket["passed"] / count, 4),
            "mean_judge_score_0_to_5": round(bucket["score_sum"] / count, 4),
            "actual_input_tokens": int(bucket["input_tokens"]),
            "actual_output_tokens": int(bucket["output_tokens"]),
            "actual_total_tokens": total_tokens,
            "mean_tokens_per_case": round(total_tokens / count, 2),
            "actual_model_calls": int(bucket["model_calls"]),
            "mean_sequential_latency_ms": round(bucket["latency_ms_sum"] / count, 2),
        }

    return {
        "variants": {variant: render(totals[variant]) for variant in VARIANTS},
        "families": {
            family: {variant: render(bucket) for variant, bucket in by_variant.items()}
            for family, by_variant in sorted(family_totals.items())
        },
        "common_missing_requirements": {
            variant: failures[variant].most_common(8) for variant in VARIANTS
        },
    }


async def run_live_benchmark(
    *,
    limit: int | None = None,
    concurrency: int = 3,
    stratified: bool = False,
    timeout_seconds: int = DEFAULT_CALL_TIMEOUT_SECONDS,
    batch_size: int = 6,
    checkpoint_path: Path | None = None,
    resume_path: Path | None = None,
) -> dict[str, Any]:
    """Run the provider-backed experiment and return raw outputs plus summary."""
    from config import settings
    from services.llm.router import get_llm_client

    if not settings.llm_required:
        raise RuntimeError("Set LLM_REQUIRED=true before running a live benchmark.")
    client = get_llm_client("fast")
    if getattr(client, "provider_name", "") == "mock":
        raise RuntimeError("A real LLM provider is required; mock responses are not valid experiment data.")

    cases = load_live_cases(limit=limit, stratified=stratified)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    conditions = {
        "cases": len(cases),
        "concurrency": max(1, concurrency),
        "batch_size": max(1, batch_size),
        "call_timeout_seconds": max(5, timeout_seconds),
        "stratified_case_selection": stratified,
        "same_model_for_generation_and_judging": True,
        "single_agent": "one real call with course card, learner profile, and matched skills",
        "multi_agent_stateless": "real specialist calls but no profile or Skill injection",
        "adaptive_tutor": "real specialist calls with profile and matched Skills",
        "judge": "blind per-output LLM rubric; variant name is omitted from the judge prompt",
        "resumed_from_checkpoint": str(resume_path) if resume_path else None,
    }
    limitations = [
        "Scenario prompts and profile values are hand-authored fixtures, not student logs.",
        "The benchmark measures response-orchestration rubric adherence, not learning gain.",
        "The same configured model is used to generate and judge, so judge bias remains a risk.",
        "The course card is scope-only; factual RAG quality is evaluated separately by retrieval_cs229_v2.",
    ]

    def build_artifact(results: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "benchmark_version": BENCHMARK_VERSION,
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "provider": getattr(client, "provider_name", "unknown"),
            "model": getattr(client, "model", settings.llm_model),
            "conditions": conditions,
            "scope_limitations": limitations,
            "cases_completed": len(results),
            "summary": _aggregate(results),
            "cases": results,
        }

    results: list[dict[str, Any]] = []
    if resume_path and resume_path.exists():
        previous = json.loads(resume_path.read_text(encoding="utf-8"))
        previous_cases = list(previous.get("cases") or [])
        completed_ids = {str(item.get("case", {}).get("case_id")) for item in previous_cases}
        results.extend(previous_cases)
        cases = [case for case in cases if case.case_id not in completed_ids]
    # Cases run concurrently but every provider call shares the semaphore.
    # Keep only a small batch of case tasks alive.  Creating all 120 tasks at
    # once can cause an OpenAI-compatible gateway to queue requests before the
    # semaphore is reached, defeating the intended concurrency bound.
    safe_batch_size = max(1, batch_size)
    for start in range(0, len(cases), safe_batch_size):
        batch = cases[start : start + safe_batch_size]
        tasks = [
            asyncio.create_task(
                _run_case(client, case, semaphore, timeout_seconds=max(5, timeout_seconds))
            )
            for case in batch
        ]
        for task in asyncio.as_completed(tasks):
            try:
                results.append(await task)
            except Exception as exc:
                results.append({
                    "case": {"case_id": "unknown", "family": "runner_error"},
                    "variants": {},
                    "error_type": type(exc).__name__,
                })
            if checkpoint_path:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                # ASCII escaping keeps checkpointing safe even if a provider
                # returns an unpaired surrogate or other non-UTF-8 character.
                checkpoint_path.write_text(
                    json.dumps(build_artifact(results), ensure_ascii=True, indent=2),
                    encoding="utf-8",
                )

    artifact = build_artifact(results)
    if checkpoint_path:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(json.dumps(artifact, ensure_ascii=True, indent=2), encoding="utf-8")
    return artifact


def _default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(".data") / "evaluations" / f"{BENCHMARK_VERSION}_{stamp}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AdaptiveTutor with a real configured LLM provider.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases (useful for a pilot).")
    parser.add_argument("--stratified", action="store_true", help="For a limited pilot, round-robin across the six scenario families.")
    parser.add_argument("--concurrency", type=int, default=3, help="Maximum in-flight provider calls.")
    parser.add_argument("--batch-size", type=int, default=6, help="Number of case tasks kept alive before checkpointing the next batch.")
    parser.add_argument("--call-timeout", type=int, default=DEFAULT_CALL_TIMEOUT_SECONDS, help="Per-provider-call timeout in seconds.")
    parser.add_argument("--output", type=Path, default=None, help="Path for the raw JSON artifact.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from an existing checkpoint and skip completed case IDs.")
    args = parser.parse_args()
    output = args.output or _default_output_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = asyncio.run(
        run_live_benchmark(
            limit=args.limit,
            concurrency=args.concurrency,
            stratified=args.stratified,
            timeout_seconds=args.call_timeout,
            batch_size=args.batch_size,
            checkpoint_path=output,
            resume_path=args.resume,
        )
    )
    print(json.dumps({"output": str(output), "summary": artifact["summary"], "conditions": artifact["conditions"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
