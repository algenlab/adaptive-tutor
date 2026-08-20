"""Coordinate the frozen 24x2 longitudinal benchmark with concurrency 24."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys

from services.evaluation.production_comparison import TaskCard, _atomic_write, _judge_pair
from services.evaluation.strong_benchmark import STRONG_EPISODES


VARIANTS = ("single_agent_memory", "upgraded_adaptive_tutor")
MAX_CONCURRENCY = 24
WORKER_TIMEOUT_SECONDS = 1600


async def _provider_preflight() -> dict:
    from services.llm.router import get_llm_client
    client = get_llm_client("fast")
    raw, usage = await client.chat(
        "Return JSON only.", "Return {\"ok\":true}.", max_tokens=1000,
        response_format={"type": "json_object"},
    )
    if not raw.strip():
        raise RuntimeError("Provider preflight returned empty content")
    return {"provider": client.provider_name, "model": client.model, "usage": usage or {}}


async def _worker(job: dict, run_dir: Path, semaphore: asyncio.Semaphore, offline: bool) -> dict:
    stem = f"{job['task_id']}__{job['variant']}"
    output = run_dir / f"{stem}.json"
    database = (run_dir / f"{stem}.db").resolve()
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": "apps/api",
        "DATABASE_URL": f"sqlite+aiosqlite:///{database.as_posix()}",
        "LLM_REQUIRED": "false" if offline else "true",
        "PARALLEL_CONTEXT_LOADING": "false",
        "PYTHONUTF8": "1",
    })
    command = [
        sys.executable, "-m", "services.evaluation.strong_episode_worker",
        "--task-id", job["task_id"], "--variant", job["variant"], "--output", str(output),
    ]
    if offline:
        command.append("--offline-fixture")
    async with semaphore:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=str(Path.cwd()), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=WORKER_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return {"status": "failed", "episode": {"task_id": job["task_id"]},
                    "variant": job["variant"], "error_type": "WorkerTimeout"}
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))
    return {
        "status": "failed", "episode": {"task_id": job["task_id"]},
        "variant": job["variant"], "error_type": "WorkerExit",
        "error": (stderr or stdout).decode("utf-8", errors="replace")[-1500:],
    }


def _summary(results: list[dict], variant: str) -> dict:
    rows = [item for item in results if item.get("variant") == variant]
    complete = [item for item in rows if item.get("status") == "complete"]
    passed = [item for item in complete if (item.get("score") or {}).get("passed")]
    tokens = [int((item.get("row") or {}).get("tokens") or 0) for item in rows]
    latencies = [float((item.get("row") or {}).get("wall_time_ms") or item.get("wall_time_ms") or 0) for item in rows]
    by_family = {}
    for family in ("answer_routing", "memory_resolution", "cross_session", "rag_recovery"):
        family_rows = [item for item in rows if (item.get("episode") or {}).get("family") == family]
        by_family[family] = {
            "passed": sum(bool((item.get("score") or {}).get("passed")) for item in family_rows),
            "tasks": len(family_rows),
        }
    return {
        "tasks": len(rows), "completed": len(complete), "passed": len(passed),
        "success_rate": round(len(passed) / max(1, len(rows)), 4),
        "total_tokens": sum(tokens),
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0,
        "p95_latency_ms": round(sorted(latencies)[min(len(latencies)-1, int(len(latencies)*.95))], 1) if latencies else 0,
        "critic_triggered": sum(int((item.get("row") or {}).get("critic_triggered") or 0) for item in rows),
        "fallback_used": sum(int((item.get("row") or {}).get("fallback_used") or 0) for item in rows),
        "errors": Counter(item.get("error_type") for item in rows if item.get("status") != "complete").most_common(),
        "check_failures": Counter(
            name for item in complete for name, ok in ((item.get("score") or {}).get("checks") or {}).items() if not ok
        ).most_common(),
        "by_family": by_family,
    }


async def run(output: Path, run_dir: Path, offline: bool, offline_gate: Path | None) -> dict:
    if not offline:
        if offline_gate is None:
            raise ValueError("--offline-gate is required for a real run")
        gate = json.loads(offline_gate.read_text(encoding="utf-8"))
        if gate.get("status") != "complete" or len(gate.get("results") or []) != 48:
            raise RuntimeError("Offline 48-worker protocol gate did not complete")
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "benchmark_version": "adaptive_tutor_strong_longitudinal_24x2_v1",
        "status": "initialized", "offline_fixture": offline,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "conditions": {
            "episodes": 24, "variants": list(VARIANTS), "executions": 48,
            "max_concurrency": MAX_CONCURRENCY, "one_sample_per_task_variant": True,
            "react_iterations": 3, "shared_task_token_limit": 260000,
        },
        "results": [], "summary": {}, "judge_rows": [],
    }
    _atomic_write(output, artifact)
    if not offline:
        try:
            artifact["preflight"] = await _provider_preflight()
        except Exception as exc:
            artifact.update(status="provider_preflight_failed", error=str(exc)[:500])
            _atomic_write(output, artifact)
            return artifact
    jobs = [{"task_id": ep.task_id, "variant": variant} for ep in STRONG_EPISODES for variant in VARIANTS]
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    tasks = [asyncio.create_task(_worker(job, run_dir, semaphore, offline)) for job in jobs]
    artifact["status"] = "running"
    _atomic_write(output, artifact)
    for completed in asyncio.as_completed(tasks):
        artifact["results"].append(await completed)
        artifact["summary"] = {variant: _summary(artifact["results"], variant) for variant in VARIANTS}
        _atomic_write(output, artifact)

    if not offline:
        from services.llm.router import get_llm_client
        client = get_llm_client("fast")
        judge_sem = asyncio.Semaphore(MAX_CONCURRENCY)
        by_key: dict[str, dict] = {}
        for item in artifact["results"]:
            by_key.setdefault((item.get("episode") or {}).get("task_id"), {})[item.get("variant")] = item

        async def judge(index: int, episode):
            pair = by_key.get(episode.task_id, {})
            if not all((pair.get(v) or {}).get("status") == "complete" for v in VARIANTS):
                return {"task_id": episode.task_id, "ok": False, "reason": "incomplete_pair"}
            adaptive_first = index % 2 == 0
            single = str((pair[VARIANTS[0]].get("row") or {}).get("final_answer") or "")
            adaptive = str((pair[VARIANTS[1]].get("row") or {}).get("final_answer") or "")
            answers = {"A": adaptive if adaptive_first else single, "B": single if adaptive_first else adaptive}
            card = TaskCard(
                task_id=episode.task_id, family=episode.family, topic=episode.topic,
                goal=f"Continue learning {episode.topic} and address {episode.relevant_error}",
                topic_id=episode.task_id, mastery_before=.35, error_type=episode.relevant_error,
                preference=episode.preference, answer_correct=episode.answer_correct,
                expected_action=episode.expected_action,
            )
            result = await _judge_pair(client, card, answers, judge_sem)
            return {"task_id": episode.task_id, "ok": result.get("ok", False),
                    "scores": result.get("scores") or {}, "adaptive_first": adaptive_first,
                    "usage": result.get("usage") or {}}
        artifact["judge_rows"] = await asyncio.gather(*(judge(i, ep) for i, ep in enumerate(STRONG_EPISODES)))

    artifact["summary"] = {variant: _summary(artifact["results"], variant) for variant in VARIANTS}
    artifact["status"] = "complete"
    artifact["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write(output, artifact)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--offline-fixture", action="store_true")
    parser.add_argument("--offline-gate", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    result = asyncio.run(run(args.output, args.run_dir, args.offline_fixture, args.offline_gate))
    print(json.dumps({"status": result["status"], "summary": result.get("summary")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
