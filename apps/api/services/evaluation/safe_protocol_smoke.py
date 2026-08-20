"""Run one offline Single/Adaptive pair through the real service chain.

No network provider is available in this module: all agent calls are routed to
ProtocolFixtureLLMClient.  The JSON artifact is checkpointed after each variant
and the run stops immediately if its global fixture-token budget is exceeded.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from database import async_session
from services.evaluation.fixture_llm import install_protocol_fixture
from services.evaluation.production_comparison import (
    SMOKE_TASK_ID,
    VARIANTS,
    _atomic_write,
    _bootstrap,
    _judge_pair,
    _run_adaptive,
    _run_single,
    _seed_fixture,
    load_task_cards,
)


OFFLINE_GLOBAL_TOKEN_BUDGET = 200_000
OFFLINE_CASE_TIMEOUT_SECONDS = 90


def _shared_smoke_checks(row: dict) -> dict[str, bool]:
    answer = str(row.get("final_answer") or "").strip()
    task = row["task"]
    checks = row.get("checks") or {}
    return {
        "pipeline_completed": bool(row.get("program_success")),
        "topic_id_correct": bool(checks.get("topic_id_correct")),
        "diagnostic_present": bool(checks.get("diagnostic_question_present")),
        "meaningful_final_answer": len(answer) >= 120 and str(task["topic"]).casefold() in answer.casefold(),
        "no_provider_error": not bool(row.get("error_type")),
    }


async def run_offline_smoke(output_path: Path) -> dict:
    os.environ["ADAPTIVE_EXPERIMENT_REACT_ITERATIONS"] = "0"
    os.environ["ADAPTIVE_EXPERIMENT_QUESTION_COUNT"] = "1"
    await _bootstrap()
    card = next(item for item in load_task_cards() if item.task_id == SMOKE_TASK_ID)
    artifact = {
        "benchmark_version": "adaptive_tutor_safe_protocol_smoke_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "offline_no_network": True,
        "task_id": card.task_id,
        "global_fixture_token_budget": OFFLINE_GLOBAL_TOKEN_BUDGET,
        "results": [],
        "judge_gate": {"status": "pending"},
    }
    _atomic_write(output_path, artifact)

    with install_protocol_fixture() as fixture:
        for variant in VARIANTS:
            started = time.perf_counter()
            async with async_session() as db:
                user_id, course_id, node_id = await _seed_fixture(db, card, variant)
                await db.commit()
                runner = _run_single if variant == VARIANTS[0] else _run_adaptive
                try:
                    row = await asyncio.wait_for(
                        runner(db, card, user_id, course_id, node_id),
                        timeout=OFFLINE_CASE_TIMEOUT_SECONDS,
                    )
                    row["wall_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
                    row["shared_smoke_checks"] = _shared_smoke_checks(row)
                    row["shared_smoke_passed"] = all(row["shared_smoke_checks"].values())
                except Exception as exc:
                    row = {
                        "task": card.to_dict() if hasattr(card, "to_dict") else card.__dict__,
                        "variant": variant,
                        "program_success": False,
                        "final_answer": "",
                        "tokens": 0,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:500],
                        "wall_time_ms": round((time.perf_counter() - started) * 1000, 1),
                        "shared_smoke_passed": False,
                    }
                artifact["results"].append(row)
                await db.rollback()

            fixture_tokens = sum(
                int(call["input_tokens"]) + int(call["output_tokens"])
                for call in fixture.call_trace
            )
            artifact["fixture_usage"] = {
                "calls": len(fixture.call_trace),
                "tokens": fixture_tokens,
                "call_trace": fixture.call_trace,
            }
            if fixture_tokens > OFFLINE_GLOBAL_TOKEN_BUDGET:
                artifact["status"] = "fixture_budget_exceeded"
                _atomic_write(output_path, artifact)
                return artifact
            _atomic_write(output_path, artifact)

        by_variant = {row["variant"]: row for row in artifact["results"]}
        answers = {
            "A": by_variant[VARIANTS[0]].get("final_answer", ""),
            "B": by_variant[VARIANTS[1]].get("final_answer", ""),
        }
        judge = await _judge_pair(fixture, card, answers, asyncio.Semaphore(1))
        scores = judge.get("scores") or {}
        valid_scores = (
            judge.get("ok")
            and set(scores) == {"A", "B"}
            and all(isinstance(scores[key], int) and 1 <= scores[key] <= 5 for key in ("A", "B"))
        )
        artifact["judge_gate"] = {
            "status": "passed" if valid_scores else "failed",
            "scores": scores if valid_scores else None,
            "reason": None if valid_scores else "Judge fixture did not return exactly two integer scores in [1,5].",
        }

    artifact["status"] = (
        "passed"
        if all(row.get("shared_smoke_passed") for row in artifact["results"])
        and artifact["judge_gate"]["status"] == "passed"
        else "failed"
    )
    artifact["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write(output_path, artifact)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing smoke artifact: {args.output}")
    result = asyncio.run(run_offline_smoke(args.output))
    print(json.dumps({
        "output": str(args.output),
        "status": result["status"],
        "fixture_usage": result.get("fixture_usage"),
        "judge_gate": result.get("judge_gate"),
        "results": [
            {"variant": row["variant"], "passed": row.get("shared_smoke_passed"), "checks": row.get("shared_smoke_checks")}
            for row in result.get("results", [])
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

