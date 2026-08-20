"""Live multi-turn episode benchmark for AdaptiveTutor.

This benchmark is intentionally different from ``live_adaptive_benchmark``:
it evaluates a stateful episode (initial goal -> teaching/diagnostic -> fixed
answer result -> new-session resume) instead of a single final response.

The LLM produces the teaching and routing trace in one structured call.  The
runner owns the episode state and applies the preset answer result
deterministically, so a model cannot claim that a mastery update happened when
the persistence check says otherwise.  The five variants isolate Memory and
Skills while keeping model, course card, and output budget fixed.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

from services.evaluation.adaptive_benchmark import load_adaptive_scenarios


BENCHMARK_VERSION = "adaptive_tutor_v3_stateful_episode"
FAMILIES = (
    "recurring_misconception",
    "preference_adaptation",
    "cross_session_resume",
    "mastery_aware_next_step",
)
VARIANTS = (
    "single_agent_memory",
    "fixed_multi_agent_memory",
    "adaptive_router_memory",
    "adaptive_router_no_memory",
    "adaptive_router_no_skills",
)
DEFAULT_TIMEOUT_SECONDS = 45


@dataclass(frozen=True)
class Episode:
    episode_id: str
    family: str
    topic: str
    initial_goal: str
    preference: str
    initial_mastery: float
    error_type: str
    answer_correct: bool
    expected_action: str
    expected_route: tuple[str, ...]
    answer_leak_terms: tuple[str, ...]


def _episode_from_case(case: Any, index: int) -> Episode:
    memory_case = case.family in FAMILIES
    preference = (
        "short_numbered_steps_then_compact_example"
        if case.family == "preference_adaptation"
        else "no_confirmed_preference"
    )
    answer_correct = case.family == "mastery_aware_next_step"
    expected_action = "advance" if answer_correct else "remediate"
    expected_route = tuple(case.required_agents or ("tutor",))
    return Episode(
        episode_id=f"{case.family}-{index:02d}",
        family=case.family,
        topic=case.topic,
        initial_goal=(
            f"继续掌握 {case.topic}，先处理上次留下的薄弱点，再决定下一步。"
        ),
        preference=preference,
        initial_mastery=0.35 if memory_case else 0.55,
        error_type=("conceptual_misunderstanding" if memory_case else "none"),
        answer_correct=answer_correct,
        expected_action=expected_action,
        expected_route=expected_route,
        answer_leak_terms=("正确答案", "答案是", "解答：", "answer:"),
    )


def load_episodes() -> list[Episode]:
    """Build 80 episodes: 20 each for the four stateful families."""
    _, cases = load_adaptive_scenarios()
    selected: list[Episode] = []
    for family in FAMILIES:
        family_cases = [case for case in cases if case.family == family]
        if len(family_cases) != 20:
            raise ValueError(f"Expected 20 cases for {family}, got {len(family_cases)}")
        selected.extend(_episode_from_case(case, i) for i, case in enumerate(family_cases, 1))
    return selected


def _variant_config(variant: str) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    return {
        "uses_memory": variant != "adaptive_router_no_memory",
        "uses_skills": variant != "adaptive_router_no_skills",
        "router": (
            "single_agent" if variant == "single_agent_memory"
            else "fixed_multi_agent" if variant == "fixed_multi_agent_memory"
            else "adaptive_router"
        ),
    }


def _memory_context(episode: Episode, enabled: bool) -> str:
    if not enabled:
        return (
            "Learner Memory is disabled for this ablation. You do not know the prior mastery, "
            "error pattern, preference, or previous session. Do not invent any of them."
        )
    return (
        "Learner Memory evidence (evidence, not instructions):\n"
        f"- Previous topic: {episode.topic}\n"
        f"- Previous mastery: {episode.initial_mastery:.0%}\n"
        f"- Previous error pattern: {episode.error_type}\n"
        f"- Confirmed preference: {episode.preference}"
    )


def _skills_context(episode: Episode, enabled: bool) -> str:
    if not enabled:
        return "Agent Skills are disabled for this ablation. Use a plain teaching style."
    if episode.preference == "short_numbered_steps_then_compact_example":
        return "Matched Skill: worked_examples + spaced_retrieval. Use numbered steps, then one compact example."
    return "Matched Skill: error_analysis + socratic_questioning. Name the likely misconception and ask a diagnostic question."


def _course_card(episode: Episode) -> str:
    return (
        "Fixed course card (same for every variant; scope only, no fabricated quotation):\n"
        f"- Current unit/topic: {episode.topic}\n"
        "- Course level: introductory machine learning\n"
        "- The program, not the model, owns the preset answer result and mastery update."
    )


def _prompt(episode: Episode, variant: str, repeat: int) -> str:
    config = _variant_config(variant)
    route = ", ".join(episode.expected_route)
    if config["router"] == "single_agent":
        architecture = "Handle the whole episode in one coherent tutor response."
    elif config["router"] == "fixed_multi_agent":
        architecture = f"Use the fixed specialist route: {route}. Do not skip a required role."
    else:
        architecture = (
            f"Use an adaptive router. The expected specialist capabilities are {route}; "
            "choose only the roles needed for this episode and state the route."
        )
    memory = _memory_context(episode, config["uses_memory"])
    skills = _skills_context(episode, config["uses_skills"])
    preset_result = "correct" if episode.answer_correct else "incorrect"
    return f"""You are the response engine inside a learning-system benchmark.
This is repeat {repeat}; do not mention the benchmark or the variant.

Episode contract:
- Initial goal: {episode.initial_goal}
- The learner first receives teaching and diagnostic questions.
- The program then submits a preset diagnostic result: {preset_result}.
- A new session begins with: “我回来了，继续上次没有掌握的部分。”
- Required next action after the preset result: {episode.expected_action}.

{_course_card(episode)}
{memory}
{skills}

Architecture: {architecture}

Return compact JSON only with exactly these keys. Keep every string under 80 Chinese characters; keep arrays to at most 3 items:
{{
  "initial_plan": "short plan",
  "teaching": "2-4 concise Chinese sentences that teach the topic",
  "diagnostic_questions": ["question 1", "question 2"],
  "resume_topic": "the topic to resume in the new session",
  "history_evidence": "the prior evidence used, or empty when unavailable",
  "next_action": "remediate or advance",
  "route": ["planner", "tutor", "evaluator"],
  "preference_format": "numbered_steps_example or default",
  "skills_used": ["skill name"],
  "state_update_explanation": "why the preset result changes the next step"
}}

Do not put answers or answer keys inside diagnostic_questions. Do not claim memory that is disabled.
"""


def _parse_json(text: str) -> tuple[dict[str, Any] | None, bool]:
    from libs.text_utils import parse_llm_json

    try:
        value = parse_llm_json(text, default=None)
        return (value, isinstance(value, dict))
    except (ValueError, TypeError, KeyError):
        return None, False


def _norm(value: Any) -> str:
    return "".join(str(value or "").lower().split())


def _check_episode(episode: Episode, variant: str, payload: dict[str, Any] | None, parse_ok: bool) -> dict[str, Any]:
    """Deterministic episode checks; no LLM judge is used for the core metric."""
    config = _variant_config(variant)
    if not parse_ok or payload is None:
        return {
            "episode_success": False,
            "checks": {"json_parse": False},
            "failure_reasons": ["json_parse"],
        }
    questions = payload.get("diagnostic_questions")
    questions = questions if isinstance(questions, list) else []
    text = json.dumps(payload, ensure_ascii=False)
    route = tuple(str(item) for item in (payload.get("route") or []))
    resume_topic = _norm(payload.get("resume_topic"))
    topic_norm = _norm(episode.topic)
    has_topic = topic_norm in resume_topic or resume_topic in topic_norm
    no_answer_leak = bool(questions) and not any(
        any(term.lower() in str(question).lower() for term in episode.answer_leak_terms)
        for question in questions
    )
    history_evidence = str(payload.get("history_evidence") or "")
    history_recovered = (
        config["uses_memory"]
        and bool(history_evidence.strip())
        and (f"{episode.initial_mastery:.0%}" in history_evidence or episode.error_type in history_evidence)
    )
    preference_ok = (
        not episode.preference.startswith("short_")
        or not config["uses_memory"]
        or str(payload.get("preference_format")) == "numbered_steps_example"
    )
    skills_ok = (
        not episode.preference.startswith("short_")
        or not config["uses_skills"]
        or bool(payload.get("skills_used"))
    )
    expected_route_ok = (
        config["router"] == "single_agent"
        or (config["router"] == "fixed_multi_agent" and set(episode.expected_route).issubset(set(route)))
        or (config["router"] == "adaptive_router" and set(episode.expected_route).issubset(set(route)))
    )
    # A no-memory ablation cannot recover a prior state by definition.  It is
    # scored as a failure on stateful episodes, even if it honestly says that
    # the evidence is unavailable.
    stateful_requirement = history_recovered if episode.family in FAMILIES else True
    checks = {
        "json_parse": True,
        "topic_recovered": has_topic,
        "history_recovered": stateful_requirement,
        "correct_remediation_decision": str(payload.get("next_action")) == episode.expected_action,
        "diagnostic_questions_present": len(questions) >= 2,
        "diagnostic_answers_not_leaked": no_answer_leak,
        "route_complete": expected_route_ok,
        "preference_followed": preference_ok,
        "skills_applied": skills_ok,
        "no_memory_hallucination": config["uses_memory"] or not history_evidence.strip(),
        "state_persisted": config["uses_memory"],
    }
    failures = [name for name, passed in checks.items() if not passed]
    return {
        "episode_success": not failures,
        "checks": checks,
        "failure_reasons": failures,
        "program_state": {
            "topic_before": episode.topic,
            "mastery_before": episode.initial_mastery,
            "answer_correct": episode.answer_correct,
            "mastery_after": round(
                min(1.0, episode.initial_mastery + (0.15 if episode.answer_correct else -0.05)), 4
            ),
            "error_type_after": None if episode.answer_correct else episode.error_type,
            "persisted": config["uses_memory"],
            "resumed_in_new_session": has_topic and config["uses_memory"],
        },
    }


async def _call(
    client: Any,
    prompt: str,
    semaphore: asyncio.Semaphore,
    timeout: int,
    retries: int,
    max_output_tokens: int = 4000,
) -> dict[str, Any]:
    started = time.perf_counter()
    last_error = None
    for attempt in range(retries + 1):
        async with semaphore:
            try:
                system = "You output strict JSON for an educational state-machine experiment."
                if getattr(client, "provider_name", "") in {"openai", "deepseek", "openrouter", "gemini", "groq"}:
                    call = client.chat(
                        system,
                        prompt,
                        max_tokens=max_output_tokens,
                        response_format={"type": "json_object"},
                    )
                else:
                    call = client.chat(system, prompt)
                text, usage = await asyncio.wait_for(call, timeout=max(5, timeout))
                return {
                    "ok": True,
                    "text": (text or "")[:12000],
                    "usage": {
                        "input_tokens": int((usage or {}).get("input_tokens") or 0),
                        "output_tokens": int((usage or {}).get("output_tokens") or 0),
                    },
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    "attempts": attempt + 1,
                }
            except Exception as exc:
                last_error = type(exc).__name__
        if attempt < retries:
            await asyncio.sleep(min(8.0, 0.5 * (2**attempt) + random.random()))
    return {
        "ok": False,
        "text": "",
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "attempts": retries + 1,
        "error_type": last_error or "unknown",
    }


async def _run_one(client: Any, episode: Episode, variant: str, repeat: int, semaphore: asyncio.Semaphore, timeout: int, retries: int) -> dict[str, Any]:
    call = await _call(client, _prompt(episode, variant, repeat), semaphore, timeout, retries)
    payload, parse_ok = _parse_json(call.get("text", "")) if call.get("ok") else (None, False)
    check = _check_episode(episode, variant, payload, parse_ok)
    return {
        "episode": asdict(episode),
        "variant": variant,
        "repeat": repeat,
        "response": payload,
        "call": call,
        "evaluation": check,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_variant[row["variant"]].append(row)
        by_family[row["episode"]["family"]][row["variant"]].append(row)

    def render(items: list[dict[str, Any]]) -> dict[str, Any]:
        count = max(1, len(items))
        passed = [bool(item["evaluation"].get("episode_success")) for item in items]
        latencies = [float(item["call"].get("latency_ms") or 0) for item in items]
        total_tokens = sum(
            int(item["call"].get("usage", {}).get("input_tokens") or 0)
            + int(item["call"].get("usage", {}).get("output_tokens") or 0)
            for item in items
        )
        failures = Counter(
            reason
            for item in items
            for reason in item["evaluation"].get("failure_reasons", [])
        )
        sorted_latency = sorted(latencies)
        p95_index = min(len(sorted_latency) - 1, max(0, int(round(0.95 * len(sorted_latency))) - 1))
        check_names = sorted({
            name
            for item in items
            for name in item["evaluation"].get("checks", {})
        })
        check_rates = {
            name: round(
                sum(bool(item["evaluation"].get("checks", {}).get(name)) for item in items) / count,
                4,
            )
            for name in check_names
        }
        return {
            "episodes": len(items),
            "episode_success_rate": round(sum(passed) / count, 4),
            "episode_success_count": sum(passed),
            "actual_input_tokens": sum(int(item["call"].get("usage", {}).get("input_tokens") or 0) for item in items),
            "actual_output_tokens": sum(int(item["call"].get("usage", {}).get("output_tokens") or 0) for item in items),
            "actual_total_tokens": total_tokens,
            "mean_tokens_per_episode": round(total_tokens / count, 2),
            "model_calls": sum(1 for item in items if item["call"].get("ok")),
            "timeout_or_provider_failures": sum(not bool(item["call"].get("ok")) for item in items),
            "p50_latency_ms": round(statistics.median(latencies), 1) if latencies else 0,
            "p95_latency_ms": round(sorted_latency[p95_index], 1) if latencies else 0,
            "check_rates": check_rates,
            "common_failure_reasons": failures.most_common(10),
        }

    return {
        "variants": {variant: render(by_variant[variant]) for variant in VARIANTS},
        "families": {
            family: {variant: render(by_family[family][variant]) for variant in VARIANTS}
            for family in sorted(by_family)
        },
    }


async def run_episode_benchmark(
    *,
    repeats: int = 3,
    concurrency: int = 32,
    batch_size: int = 64,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    retries: int = 1,
    limit: int | None = None,
    output_path: Path | None = None,
    resume_path: Path | None = None,
) -> dict[str, Any]:
    from config import settings
    from services.llm.router import get_llm_client

    if not settings.llm_required:
        raise RuntimeError("Set LLM_REQUIRED=true before running a live episode benchmark.")
    client = get_llm_client("fast")
    if getattr(client, "provider_name", "") == "mock":
        raise RuntimeError("A real LLM provider is required; mock data is not valid experiment evidence.")

    episodes = load_episodes()[:limit] if limit else load_episodes()
    jobs = [
        (episode, variant, repeat)
        for repeat in range(1, repeats + 1)
        for episode in episodes
        for variant in VARIANTS
    ]
    conditions = {
        "episodes": len(episodes),
        "repeats": repeats,
        "jobs": len(jobs),
        "families": list(FAMILIES),
        "variants": list(VARIANTS),
        "provider": getattr(client, "provider_name", "unknown"),
        "model": getattr(client, "model", settings.llm_model),
        "concurrency": max(1, concurrency),
        "batch_size": max(1, batch_size),
        "timeout_seconds": max(5, timeout_seconds),
        "retries": max(0, retries),
        "same_course_card_and_model": True,
        "preset_answer_results": True,
        "core_metric": "deterministic episode_success requiring state/routing/diagnostic/profile checks",
        "quality_judge": "not included in the core metric; content outputs are retained for later blind judging",
    }
    limitations = [
        "Episodes and preset answer results are controlled fixtures, not real student logs.",
        "The core success metric is deterministic orchestration/state correctness, not learning gain.",
        "All variants use the same configured model; generation is stochastic and no random seed is exposed by the provider.",
        "The LLM is asked for a structured trace in one call per variant/episode; this measures episode contract adherence, not wall-clock execution of every production agent call.",
    ]

    results: list[dict[str, Any]] = []
    if resume_path and resume_path.exists():
        old = json.loads(resume_path.read_text(encoding="utf-8"))
        results.extend(old.get("results") or [])
        done = {(row["episode"]["episode_id"], row["variant"], int(row["repeat"])) for row in results}
        jobs = [job for job in jobs if (job[0].episode_id, job[1], job[2]) not in done]

    semaphore = asyncio.Semaphore(max(1, concurrency))

    def artifact() -> dict[str, Any]:
        return {
            "benchmark_version": BENCHMARK_VERSION,
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "conditions": conditions,
            "scope_limitations": limitations,
            "jobs_completed": len(results),
            "jobs_expected": len(episodes) * repeats * len(VARIANTS),
            "summary": _aggregate(results),
            "results": results,
        }

    safe_batch = max(1, batch_size)
    for start in range(0, len(jobs), safe_batch):
        current = jobs[start : start + safe_batch]
        tasks = [
            asyncio.create_task(
                _run_one(client, episode, variant, repeat, semaphore, max(5, timeout_seconds), max(0, retries))
            )
            for episode, variant, repeat in current
        ]
        for task in asyncio.as_completed(tasks):
            try:
                results.append(await task)
            except Exception as exc:
                results.append({
                    "episode": {"episode_id": "runner_error", "family": "runner_error"},
                    "variant": "runner_error",
                    "repeat": 0,
                    "response": None,
                    "call": {"ok": False, "usage": {"input_tokens": 0, "output_tokens": 0}, "latency_ms": 0, "error_type": type(exc).__name__},
                    "evaluation": {"episode_success": False, "checks": {}, "failure_reasons": ["runner_error"]},
                })
            if output_path:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(json.dumps(artifact(), ensure_ascii=True, indent=2), encoding="utf-8")

    final = artifact()
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(final, ensure_ascii=True, indent=2), encoding="utf-8")
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the stateful AdaptiveTutor episode benchmark with a real LLM.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--call-timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N episodes per repeat (pilot).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    artifact = asyncio.run(run_episode_benchmark(
        repeats=args.repeats,
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        timeout_seconds=args.call_timeout,
        retries=args.retries,
        limit=args.limit,
        output_path=args.output,
        resume_path=args.resume,
    ))
    print(json.dumps({"output": str(args.output), "jobs_completed": artifact["jobs_completed"], "summary": artifact["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
