"""Recover only invalid/timeout observations from the one-pass comparison.

The first artifact was not suitable for reporting: its Single-Agent prompt
used the fixed-card label where the program-owned database node UUID was
expected, and 34 AdaptiveTutor observations hit the old 300-second limit.
This module preserves every previously successful execution, reruns only
those invalid observations (and the timeout observations once at 900 seconds),
then performs the required single blind judge pass over the reduced 20-card
comparison.  Card selection is owned by ``load_task_cards`` and is not based
on prior outcomes.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from typing import Any
import uuid

from database import async_session
from services.evaluation.production_comparison import (
    CASE_TIMEOUT_SECONDS,
    VARIANTS,
    _bootstrap,
    _judge_pair,
    _run_adaptive,
    _run_single,
    _seed_fixture,
    load_task_cards,
)


async def run_recovery(*, prior_path: Path, output_path: Path, judge_concurrency: int = 8) -> dict[str, Any]:
    from config import settings
    from services.llm.router import get_llm_client

    if not settings.llm_required:
        raise RuntimeError("LLM_REQUIRED=true is required")
    client = get_llm_client("fast")
    if getattr(client, "provider_name", "mock") == "mock":
        raise RuntimeError("A real LLM provider is required")

    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_rows = {
        (row["task"]["task_id"], row["variant"]): row
        for row in prior.get("results", [])
    }
    cards = load_task_cards()
    await _bootstrap()
    rows: list[dict[str, Any]] = []
    reused = 0
    rerun_counts = Counter()

    for card in cards:
        for variant in VARIANTS:
            previous = prior_rows.get((card.task_id, variant))
            if previous is None:
                raise RuntimeError(f"Missing prior observation for {card.task_id}/{variant}")

            # A successful execution is immutable.  Adaptive non-timeout
            # failures are also preserved; only the explicitly allowed
            # timeout reruns and the known Single-Agent protocol bug are rerun.
            is_timeout = previous.get("error_type") == "TimeoutError"
            needs_single_fix = variant == "single_agent_memory" and not previous.get("program_success")
            should_rerun = bool(is_timeout or needs_single_fix)
            if not should_rerun:
                rows.append(previous)
                reused += 1
                continue

            reason = "timeout" if is_timeout else "protocol_validation_fix"
            rerun_counts[reason] += 1
            async with async_session() as db:
                user_id, course_id, node_id = await _seed_fixture(db, card, variant)
                started = time.perf_counter()
                try:
                    runner = _run_single if variant == "single_agent_memory" else _run_adaptive
                    row = await asyncio.wait_for(
                        runner(db, card, user_id, course_id, node_id),
                        timeout=CASE_TIMEOUT_SECONDS,
                    )
                    row["wall_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
                    row["timeout_rerun"] = bool(is_timeout)
                    row["rerun_reason"] = reason
                    if is_timeout:
                        row["previous_timeout_seconds"] = 300
                        row["retry_timeout_seconds"] = CASE_TIMEOUT_SECONDS
                except asyncio.TimeoutError:
                    row = {
                        "task": asdict(card), "variant": variant, "checks": {},
                        "program_success": False, "final_answer": "", "tokens": 0,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                        "tool_calls": 0, "critic_triggered": 0, "fallback_used": 0,
                        "error_type": "TimeoutError", "error_message": "retry exceeded timeout",
                        "timeout_rerun": bool(is_timeout), "rerun_reason": reason,
                        "previous_timeout_seconds": 300 if is_timeout else None,
                        "retry_timeout_seconds": CASE_TIMEOUT_SECONDS if is_timeout else None,
                    }
                except Exception as exc:
                    row = {
                        "task": asdict(card), "variant": variant, "checks": {},
                        "program_success": False, "final_answer": "", "tokens": 0,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                        "tool_calls": 0, "critic_triggered": 0, "fallback_used": 0,
                        "error_type": type(exc).__name__, "error_message": str(exc)[:300],
                        "timeout_rerun": bool(is_timeout), "rerun_reason": reason,
                    }
                rows.append(row)
                await db.rollback()

    # One blind judge call per final task pair.  Previous judge scores are not
    # reused because the Single-Agent answers changed after the validation fix.
    judge_sem = asyncio.Semaphore(max(1, judge_concurrency))
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(row["task"]["task_id"], {})[row["variant"]] = row
    jobs = []
    for index, card in enumerate(cards):
        pair = by_task[card.task_id]
        adaptive_first = index % 2 == 0
        answers = {
            "A": pair["upgraded_adaptive_tutor"]["final_answer"] if adaptive_first else pair["single_agent_memory"]["final_answer"],
            "B": pair["single_agent_memory"]["final_answer"] if adaptive_first else pair["upgraded_adaptive_tutor"]["final_answer"],
        }
        jobs.append((card, pair, adaptive_first, _judge_pair(client, card, answers, judge_sem)))
    judged = await asyncio.gather(*(job[3] for job in jobs))
    judge_rows = []
    for (card, pair, adaptive_first, _), judge in zip(jobs, judged):
        scores = judge.get("scores") or {}
        adaptive_score = scores.get("A" if adaptive_first else "B")
        single_score = scores.get("B" if adaptive_first else "A")
        for variant, score in (("upgraded_adaptive_tutor", adaptive_score), ("single_agent_memory", single_score)):
            row = pair[variant]
            row["judge_score"] = float(score) if isinstance(score, (int, float)) else None
            row["end_to_end_success"] = bool(row.get("program_success")) and bool(
                isinstance(score, (int, float)) and float(score) >= 4.0
            )
        judge_rows.append({"task_id": card.task_id, "scores": {"adaptive": adaptive_score, "single": single_score}, "ok": judge.get("ok", False)})

    def summarize(variant: str) -> dict[str, Any]:
        selected = [row for row in rows if row["variant"] == variant]
        latencies = sorted(float(row.get("wall_time_ms") or row.get("latency_ms") or 0) for row in selected)
        scores = [float(row["judge_score"]) for row in selected if row.get("judge_score") is not None]
        checks = sorted({name for row in selected for name in row.get("checks", {})})
        return {
            "tasks": len(selected),
            "end_to_end_success_count": sum(bool(row.get("end_to_end_success")) for row in selected),
            "end_to_end_success_rate": round(sum(bool(row.get("end_to_end_success")) for row in selected) / max(1, len(selected)), 4),
            "program_success_rate": round(sum(bool(row.get("program_success")) for row in selected) / max(1, len(selected)), 4),
            "cross_session_recovery_rate": round(sum(bool(row.get("checks", {}).get("cross_session_topic_recovered")) for row in selected) / max(1, len(selected)), 4),
            "judge_mean": round(statistics.mean(scores), 3) if scores else None,
            "judge_pass_rate": round(sum(score >= 4 for score in scores) / max(1, len(scores)), 4) if scores else 0.0,
            "total_tokens": sum(int(row.get("tokens") or 0) for row in selected),
            "p95_latency_ms": round(latencies[min(len(latencies) - 1, max(0, int(0.95 * len(latencies)) - 1))], 1) if latencies else 0,
            "critic_triggers": sum(int(row.get("critic_triggered") or 0) for row in selected),
            "fallback_count": sum(int(row.get("fallback_used") or 0) for row in selected),
            "protocol_failures": sum(not bool(row.get("program_success")) for row in selected),
            "check_rates": {name: round(sum(bool(row.get("checks", {}).get(name)) for row in selected) / max(1, len(selected)), 4) for name in checks},
            "failure_reasons": Counter(row.get("error_type") or next((name for name, ok in row.get("checks", {}).items() if not ok), "unknown") for row in selected if not row.get("program_success")).most_common(10),
        }

    artifact = {
        "benchmark_version": "adaptive_tutor_production_comparison_recovery_v2",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "conditions": {
            "tasks": len(cards), "variants": list(VARIANTS),
            "runs": len(cards) * len(VARIANTS),
            "successful_observations_reused": reused,
            "reruns": dict(rerun_counts),
            "timeout_retry_seconds": CASE_TIMEOUT_SECONDS,
            "judge_calls": len(cards),
            "provider": getattr(client, "provider_name", "unknown"),
            "model": getattr(client, "model", settings.llm_model),
        },
        "scope_limitations": [
            "The 40 cards are controlled fixtures, not real student logs.",
            "Previously successful executions were reused; only timeout observations and the known topic-id validation bug were rerun.",
            "Each final task pair received one blind judge call; judge tokens are excluded from system token totals.",
            "The result estimates orchestration reliability, not causal learning gain.",
        ],
        "summary": {variant: summarize(variant) for variant in VARIANTS},
        "judge_rows": judge_rows,
        "results": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-concurrency", type=int, default=8)
    args = parser.parse_args()
    result = asyncio.run(run_recovery(prior_path=args.prior, output_path=args.output, judge_concurrency=args.judge_concurrency))
    print(json.dumps({"output": str(args.output), "summary": result["summary"], "conditions": result["conditions"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
