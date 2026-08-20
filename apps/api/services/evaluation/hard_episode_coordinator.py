"""Coordinate the fixed 12x2 hard benchmark with 24 isolated workers."""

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

from services.evaluation.discriminative_benchmark import HARD_EPISODES
from services.evaluation.production_comparison import TaskCard, _atomic_write, _judge_pair


VARIANTS = ("single_agent_memory", "upgraded_adaptive_tutor")
MAX_CONCURRENCY = 24
WORKER_TIMEOUT_SECONDS = 1300


def _require_gate(path: Path, expected_status: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != expected_status:
        raise RuntimeError(f"Gate did not pass: {path} status={payload.get('status')}")
    return payload


async def _provider_preflight() -> dict:
    from services.llm.router import get_llm_client
    client = get_llm_client("fast")
    raw, usage = await client.chat(
        # DeepSeek reasoning models may spend a small output allowance on
        # hidden reasoning and return an empty visible body.  This is only a
        # provider health check, not a benchmark sample.
        "Return JSON only.", "Return {\"ok\":true}.", max_tokens=1000,
        response_format={"type": "json_object"},
    )
    if not raw.strip():
        raise RuntimeError("Provider preflight returned empty content")
    return {
        "provider": getattr(client, "provider_name", "unknown"),
        "model": getattr(client, "model", "unknown"),
        "usage": usage or {},
    }


async def _run_worker(job: dict, run_dir: Path, semaphore: asyncio.Semaphore) -> dict:
    task_id = job["task_id"]
    variant = job["variant"]
    stem = f"{task_id}__{variant}"
    output = run_dir / f"{stem}.json"
    database = run_dir / f"{stem}.db"
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))

    env = os.environ.copy()
    env.update({
        "PYTHONPATH": "apps/api",
        "DATABASE_URL": f"sqlite+aiosqlite:///{database.as_posix()}",
        "LLM_REQUIRED": "true",
        "PARALLEL_CONTEXT_LOADING": "false",
        # A production comparison must exercise the architecture being
        # claimed.  Zero iterations is useful only for protocol smoke tests.
        "ADAPTIVE_EXPERIMENT_REACT_ITERATIONS": "3",
        "ADAPTIVE_EXPERIMENT_QUESTION_COUNT": "1",
        "ADAPTIVE_EXPERIMENT_MAX_OUTPUT_TOKENS": "12000",
        "PYTHONUTF8": "1",
    })
    command = [
        sys.executable, "-m", "services.evaluation.hard_episode_worker",
        "--task-id", task_id, "--variant", variant, "--output", str(output),
    ]
    async with semaphore:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(Path.cwd()),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=WORKER_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return {
                "status": "failed", "episode": {"task_id": task_id}, "variant": variant,
                "error_type": "WorkerTimeout", "error": f"exceeded {WORKER_TIMEOUT_SECONDS}s",
            }
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))
    return {
        "status": "failed", "episode": {"task_id": task_id}, "variant": variant,
        "error_type": "WorkerExit", "error": (stderr or stdout).decode("utf-8", errors="replace")[-1000:],
        "returncode": process.returncode,
    }


def _summary(results: list[dict], variant: str) -> dict:
    selected = [item for item in results if item.get("variant") == variant]
    completed = [item for item in selected if item.get("status") == "complete"]
    passed = [item for item in completed if (item.get("score") or {}).get("passed")]
    tokens = [int(((item.get("row") or {}).get("tokens") or (item.get("budget") or {}).get("total_tokens") or 0)) for item in selected]
    latencies = [float((item.get("row") or {}).get("wall_time_ms") or item.get("wall_time_ms") or 0) for item in selected]
    return {
        "tasks": len(selected),
        "workers_completed": len(completed),
        "shared_outcome_passed": len(passed),
        "shared_outcome_rate": round(len(passed) / len(selected), 4) if selected else 0.0,
        "total_tokens": sum(tokens),
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": round(sorted(latencies)[min(len(latencies)-1, int(len(latencies)*0.95))], 1) if latencies else 0.0,
        "errors": Counter(item.get("error_type") or "none" for item in selected if item.get("status") != "complete").most_common(),
        "check_failures": Counter(
            name for item in completed for name, ok in (item.get("score", {}).get("checks") or {}).items() if not ok
        ).most_common(),
    }


async def run(output: Path, run_dir: Path, offline_gate: Path, real_gate: Path) -> dict:
    _require_gate(offline_gate, "passed")
    real = _require_gate(real_gate, "smoke_passed")
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "benchmark_version": "adaptive_tutor_discriminative_12x2_v1",
        "status": "initialized",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "conditions": {
            "episodes": 12, "variants": list(VARIANTS), "workers": 24,
            "max_concurrency": MAX_CONCURRENCY, "one_sample_per_task_variant": True,
            "react_iterations": 3, "offline_gate": str(offline_gate), "real_gate": str(real_gate),
            "real_smoke_tokens": real.get("smoke_gate", {}).get("system_tokens"),
        },
        "results": [], "summary": {}, "judge_rows": [],
    }
    _atomic_write(output, artifact)
    try:
        artifact["preflight"] = await _provider_preflight()
    except Exception as exc:
        artifact["status"] = "provider_preflight_failed"
        artifact["error"] = str(exc)[:500]
        _atomic_write(output, artifact)
        return artifact

    jobs = [
        {"task_id": episode.task_id, "variant": variant}
        for episode in HARD_EPISODES for variant in VARIANTS
    ]
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    tasks = [asyncio.create_task(_run_worker(job, run_dir, semaphore)) for job in jobs]
    artifact["status"] = "running"
    _atomic_write(output, artifact)
    for completed in asyncio.as_completed(tasks):
        result = await completed
        artifact["results"].append(result)
        artifact["summary"] = {variant: _summary(artifact["results"], variant) for variant in VARIANTS}
        _atomic_write(output, artifact)

    # Judge preflight uses two complete pairs. If either is invalid, no full
    # judge run is launched and deterministic shared outcomes remain primary.
    from services.llm.router import get_llm_client
    client = get_llm_client("fast")
    by_key = {(item.get("episode") or {}).get("task_id"): {} for item in artifact["results"]}
    for item in artifact["results"]:
        by_key.setdefault((item.get("episode") or {}).get("task_id"), {})[item.get("variant")] = item
    judge_sem = asyncio.Semaphore(MAX_CONCURRENCY)
    valid_pairs = []
    for episode in HARD_EPISODES:
        pair = by_key.get(episode.task_id, {})
        if all((pair.get(variant) or {}).get("status") == "complete" for variant in VARIANTS):
            valid_pairs.append((episode, pair))
    gate_pairs = valid_pairs[:2]
    gate_ok = len(gate_pairs) == 2
    for episode, pair in gate_pairs:
        card = TaskCard(
            task_id=episode.task_id, family=episode.family, topic=episode.topic,
            goal=f"Continue learning {episode.topic}", topic_id=episode.task_id,
            mastery_before=0.35, error_type="conceptual", preference=episode.preference,
            answer_correct=False, expected_action="remediate",
        )
        answers = {
            "A": (pair[VARIANTS[0]].get("row") or {}).get("final_answer", ""),
            "B": (pair[VARIANTS[1]].get("row") or {}).get("final_answer", ""),
        }
        judge = await _judge_pair(client, card, answers, judge_sem)
        scores = judge.get("scores") or {}
        valid = judge.get("ok") and set(scores) == {"A", "B"} and all(isinstance(scores[k], (int, float)) for k in ("A", "B"))
        gate_ok = gate_ok and bool(valid)
        artifact["judge_rows"].append({"task_id": episode.task_id, "gate": True, "ok": bool(valid), "scores": scores if valid else None})
        _atomic_write(output, artifact)
    artifact["judge_gate"] = {"passed": gate_ok, "tested_pairs": len(gate_pairs)}

    if gate_ok:
        remaining = valid_pairs[2:]
        async def judge_one(index_pair):
            index, (episode, pair) = index_pair
            card = TaskCard(
                task_id=episode.task_id, family=episode.family, topic=episode.topic,
                goal=f"Continue learning {episode.topic}", topic_id=episode.task_id,
                mastery_before=0.35, error_type="conceptual", preference=episode.preference,
                answer_correct=False, expected_action="remediate",
            )
            adaptive_first = index % 2 == 0
            single = (pair[VARIANTS[0]].get("row") or {}).get("final_answer", "")
            adaptive = (pair[VARIANTS[1]].get("row") or {}).get("final_answer", "")
            answers = {"A": adaptive if adaptive_first else single, "B": single if adaptive_first else adaptive}
            judged = await _judge_pair(client, card, answers, judge_sem)
            scores = judged.get("scores") or {}
            return {"task_id": episode.task_id, "gate": False, "ok": judged.get("ok", False), "scores": scores, "adaptive_first": adaptive_first}
        artifact["judge_rows"].extend(await asyncio.gather(*(judge_one(item) for item in enumerate(remaining, 2))))

    artifact["summary"] = {variant: _summary(artifact["results"], variant) for variant in VARIANTS}
    artifact["status"] = "complete"
    artifact["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write(output, artifact)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--offline-gate", type=Path, required=True)
    parser.add_argument("--real-gate", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    result = asyncio.run(run(args.output, args.run_dir, args.offline_gate, args.real_gate))
    print(json.dumps({"status": result["status"], "summary": result.get("summary"), "judge_gate": result.get("judge_gate")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
