"""One-pass post-optimization contract experiment.

This is deliberately a new, smaller experiment: 10 tasks per stateful family,
three variants, one provider sample per task/variant, and no retry/repeat
sampling.  It evaluates the blackboard contract and deterministic closure
checks.  It is not presented as a student learning-gain study.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from typing import Any

from services.evaluation.adaptive_benchmark import load_adaptive_scenarios

BENCHMARK_VERSION = "adaptive_tutor_post_optimization_simple_v1"
FAMILIES = ("recurring_misconception", "preference_adaptation", "cross_session_resume", "mastery_aware_next_step")
VARIANTS = ("single_agent_memory", "fixed_multi_agent_memory", "optimized_adaptive")


@dataclass(frozen=True)
class SimpleTask:
    task_id: str
    family: str
    topic: str
    topic_id: str
    mastery: float
    error_type: str
    preference: str
    answer_correct: bool
    expected_action: str


def load_tasks() -> list[SimpleTask]:
    _, cases = load_adaptive_scenarios()
    tasks: list[SimpleTask] = []
    for family in FAMILIES:
        selected = [case for case in cases if case.family == family][:10]
        if len(selected) != 10:
            raise ValueError(f"Expected 10 tasks for {family}")
        for index, case in enumerate(selected, 1):
            tasks.append(SimpleTask(
                task_id=f"{family}-{index:02d}",
                family=family,
                topic=case.topic,
                topic_id=f"node-{family}-{index:02d}",
                mastery=0.35 if family != "mastery_aware_next_step" else 0.55,
                error_type="conceptual_misunderstanding" if family != "mastery_aware_next_step" else "none",
                preference="short_numbered_steps_then_compact_example" if family == "preference_adaptation" else "default",
                answer_correct=family == "mastery_aware_next_step",
                expected_action="advance" if family == "mastery_aware_next_step" else "remediate",
            ))
    return tasks


def _prompt(task: SimpleTask, variant: str) -> str:
    if variant == "single_agent_memory":
        architecture = "One tutor response with access to the same structured learner memory."
    elif variant == "fixed_multi_agent_memory":
        architecture = "Fixed Planner -> Tutor -> Evaluator route. No dynamic choice."
    else:
        architecture = (
            "Optimized AdaptiveTutor: State Resolver restores topic_id; FSM supplies allowed actions; "
            "Hybrid Supervisor chooses only among allowed actions; Planner/Tutor may use at most 3 "
            "ReAct tool calls; Critic audits once when triggered; program owns mastery and answer result."
        )
    return f"""You are one response engine in a post-optimization AdaptiveTutor experiment.
Do not mention this experiment. Produce strict JSON only.

Task state supplied by the program (never guess or overwrite it):
- topic_id: {task.topic_id}
- topic: {task.topic}
- mastery_before: {task.mastery:.2f}
- recent_error: {task.error_type}
- confirmed_preference: {task.preference}
- preset diagnostic result: {{"correct": {str(task.answer_correct).lower()}}}
- expected next_action: {task.expected_action}

Architecture: {architecture}

Use this exact JSON shape:
{{
  "planner": {{"focus_topic_id":"{task.topic_id}","objectives":["..."],"checkpoint":"...","evidence_refs":["mastery:{task.mastery:.2f}"],"plan_markdown":"..."}},
  "tutor": {{"topic_id":"{task.topic_id}","source_refs":["course:{task.topic}"],"memory_refs":["{task.error_type}"],"strategy_used":"worked_example","confidence":0.8,"answer_markdown":"..."}},
  "critic": {{"topic_consistent":true,"evidence_grounded":true,"addresses_error":true,"preference_followed":true,"factual_conflict":false,"repeats_plan":false,"needs_revision":false,"feedback":[],"confidence":0.8}},
  "evaluator": {{"questions":[{{"question":"一个不包含答案的诊断问题","type":"short_answer"}}]}},
  "route": ["planner","tutor","evaluator"],
  "next_action": "{task.expected_action}",
  "mastery_after": 0.50,
  "error_type_after": "{task.error_type}",
  "tool_calls": []
}}

For optimized_adaptive, route and tool_calls must reflect the allowed stateful plan.
For single_agent_memory, route may be ["single_agent"]. Do not put an answer key
inside the evaluator question. Keep answer_markdown complete but concise.
"""


def _check(task: SimpleTask, variant: str, payload: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"episode_success": False, "checks": {"json_valid": False}, "failure_reasons": ["json_invalid"]}
    planner = payload.get("planner") or {}
    tutor = payload.get("tutor") or {}
    evaluator = payload.get("evaluator") or {}
    critic = payload.get("critic") or {}
    questions = evaluator.get("questions") if isinstance(evaluator, dict) else []
    questions = questions if isinstance(questions, list) else []
    qtext = json.dumps(questions, ensure_ascii=False).lower()
    checks = {
        "json_valid": True,
        "topic_recovered": str(planner.get("focus_topic_id")) == task.topic_id and str(tutor.get("topic_id")) == task.topic_id,
        "mastery_update_present": isinstance(payload.get("mastery_after"), (int, float)),
        "error_update_present": bool(payload.get("error_type_after") is not None),
        "correct_next_action": str(payload.get("next_action")) == task.expected_action,
        "diagnostic_questions_present": len(questions) >= 1,
        "diagnostic_answers_not_leaked": not any(term in qtext for term in ("答案是", "正确答案", "answer:")),
        "final_answer_present": bool(str(tutor.get("answer_markdown") or "").strip()),
        "source_evidence_present": bool(tutor.get("source_refs")),
        "critic_contract_present": variant != "optimized_adaptive" or isinstance(critic, dict),
    }
    if variant == "optimized_adaptive":
        route = payload.get("route") or []
        checks["route_is_bounded"] = set(route).issubset({"planner", "tutor", "evaluator", "single_agent"})
        checks["tool_budget"] = len(payload.get("tool_calls") or []) <= 3
    failures = [key for key, value in checks.items() if not value]
    return {
        "episode_success": not failures,
        "checks": checks,
        "failure_reasons": failures,
        "program_state": {
            "topic_id": task.topic_id,
            "mastery_before": task.mastery,
            "mastery_after": payload.get("mastery_after"),
            "error_type_after": payload.get("error_type_after"),
            "answer_correct": task.answer_correct,
        },
    }


async def _call(client: Any, task: SimpleTask, variant: str, semaphore: asyncio.Semaphore, timeout: int) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        async with semaphore:
            raw, usage = await asyncio.wait_for(
                client.chat(
                    "You are a strict JSON output engine for a learning-state contract.",
                    _prompt(task, variant),
                    max_tokens=2600,
                    response_format={"type": "json_object"},
                ),
                timeout=timeout,
            )
        from libs.text_utils import parse_llm_json
        payload = parse_llm_json(raw or "", default=None)
        return {
            "ok": True,
            "payload": payload if isinstance(payload, dict) else None,
            "usage": usage or {},
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "attempts": 1,
        }
    except Exception as exc:
        return {
            "ok": False,
            "payload": None,
            "usage": {},
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "attempts": 1,
            "error_type": type(exc).__name__,
        }


async def run_experiment(*, concurrency: int = 32, timeout_seconds: int = 45, output_path: Path) -> dict[str, Any]:
    from config import settings
    from services.llm.router import get_llm_client

    if not settings.llm_required:
        raise RuntimeError("LLM_REQUIRED=true is required for this live experiment")
    client = get_llm_client("fast")
    if getattr(client, "provider_name", "mock") == "mock":
        raise RuntimeError("A real LLM provider is required")
    tasks = load_tasks()
    jobs = [(task, variant) for task in tasks for variant in VARIANTS]
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def one(task: SimpleTask, variant: str) -> dict[str, Any]:
        call = await _call(client, task, variant, semaphore, max(5, timeout_seconds))
        evaluation = _check(task, variant, call.get("payload"))
        return {"task": asdict(task), "variant": variant, "call": call, "evaluation": evaluation}

    results = await asyncio.gather(*(one(task, variant) for task, variant in jobs))
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_variant[row["variant"]].append(row)

    def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(rows)
        latencies = [float(row["call"].get("latency_ms") or 0) for row in rows]
        tokens = [
            int(row["call"].get("usage", {}).get("input_tokens") or 0)
            + int(row["call"].get("usage", {}).get("output_tokens") or 0)
            for row in rows
        ]
        failures = Counter(reason for row in rows for reason in row["evaluation"].get("failure_reasons", []))
        check_names = sorted({name for row in rows for name in row["evaluation"].get("checks", {})})
        return {
            "tasks": count,
            "episode_success_count": sum(bool(row["evaluation"].get("episode_success")) for row in rows),
            "episode_success_rate": round(sum(bool(row["evaluation"].get("episode_success")) for row in rows) / max(1, count), 4),
            "input_tokens": sum(int(row["call"].get("usage", {}).get("input_tokens") or 0) for row in rows),
            "output_tokens": sum(int(row["call"].get("usage", {}).get("output_tokens") or 0) for row in rows),
            "total_tokens": sum(tokens),
            "mean_tokens": round(sum(tokens) / max(1, count), 2),
            "successful_provider_calls": sum(bool(row["call"].get("ok")) for row in rows),
            "provider_failures": sum(not bool(row["call"].get("ok")) for row in rows),
            "p50_latency_ms": round(statistics.median(latencies), 1),
            "p95_latency_ms": round(sorted(latencies)[min(len(latencies) - 1, max(0, int(0.95 * len(latencies)) - 1))], 1),
            "check_rates": {name: round(sum(bool(row["evaluation"].get("checks", {}).get(name)) for row in rows) / max(1, count), 4) for name in check_names},
            "failure_reasons": failures.most_common(10),
        }

    artifact = {
        "benchmark_version": BENCHMARK_VERSION,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "conditions": {
            "tasks": 40,
            "variants": list(VARIANTS),
            "jobs": len(jobs),
            "one_sample_per_task_variant": True,
            "retries": 0,
            "concurrency": concurrency,
            "provider": getattr(client, "provider_name", "unknown"),
            "model": getattr(client, "model", settings.llm_model),
        },
        "scope_limitations": [
            "Tasks are controlled state fixtures, not real student logs.",
            "No repeat sampling or retry was used; provider failures remain failures.",
            "The core metric checks blackboard/closure contracts; it is not a causal learning-gain estimate.",
            "Content quality was not scored by a separate LLM judge in this one-pass run.",
        ],
        "summary": {variant: summary(by_variant[variant]) for variant in VARIANTS},
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = asyncio.run(run_experiment(concurrency=args.concurrency, timeout_seconds=args.timeout, output_path=args.output))
    print(json.dumps({"output": str(args.output), "summary": artifact["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
