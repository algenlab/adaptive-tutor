"""Rescore stored strong-benchmark artifacts without new model calls."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from services.evaluation.strong_benchmark import STRONG_EPISODES, score_episode
from services.evaluation.strong_episode_worker import _adaptive_action


VARIANTS = ("single_agent_memory", "upgraded_adaptive_tutor")


def _summary(rows: list[dict], variant: str) -> dict:
    selected = [row for row in rows if row["variant"] == variant]
    passed = [row for row in selected if row["score"]["passed"]]
    latencies = [float(row["latency_ms"]) for row in selected]
    by_family = {}
    for family in ("answer_routing", "memory_resolution", "cross_session", "rag_recovery"):
        family_rows = [row for row in selected if row["family"] == family]
        by_family[family] = {
            "passed": sum(row["score"]["passed"] for row in family_rows),
            "tasks": len(family_rows),
        }
    return {
        "tasks": len(selected), "passed": len(passed),
        "success_rate": round(len(passed) / max(1, len(selected)), 4),
        "total_tokens": sum(int(row["tokens"]) for row in selected),
        "median_latency_ms": round(statistics.median(latencies), 1),
        "p95_latency_ms": round(sorted(latencies)[min(len(latencies)-1, int(len(latencies)*.95))], 1),
        "model_calls": sum(int(row["model_calls"]) for row in selected),
        "tool_calls": sum(int(row["tool_calls"]) for row in selected),
        "critic_triggered": sum(int(row["critic_triggered"]) for row in selected),
        "fallback_used": sum(int(row["fallback_used"]) for row in selected),
        "tasks_with_fallback": sum(bool(row["fallback_used"]) for row in selected),
        "check_failures": Counter(
            name for row in selected for name, ok in row["score"]["checks"].items() if not ok
        ).most_common(),
        "by_family": by_family,
    }


def build(source: Path) -> dict:
    raw = json.loads(source.read_text(encoding="utf-8"))
    episode_by_id = {episode.task_id: episode for episode in STRONG_EPISODES}
    rows = []
    for item in raw.get("results") or []:
        episode = episode_by_id[item["episode"]["task_id"]]
        observation = dict(item.get("observation") or {})
        if item.get("variant") == "upgraded_adaptive_tutor":
            observation["action"] = _adaptive_action(item.get("row") or {})
        score = score_episode(episode, observation)
        system = item.get("row") or {}
        rows.append({
            "task_id": episode.task_id, "family": episode.family,
            "variant": item.get("variant"), "observation": observation,
            "score": score, "tokens": int(system.get("tokens") or 0),
            "latency_ms": float(system.get("wall_time_ms") or 0),
            "model_calls": int((system.get("budget") or {}).get("calls") or 0),
            "tool_calls": int(system.get("tool_calls") or 0),
            "critic_triggered": int(system.get("critic_triggered") or 0),
            "fallback_used": int(system.get("fallback_used") or 0),
        })
    return {
        "benchmark_version": "adaptive_tutor_strong_longitudinal_24x2_audited_v2",
        "source_artifact": str(source), "new_model_calls": 0,
        "rescored_at": datetime.now(timezone.utc).isoformat(),
        "correction": (
            "Adaptive route is derived from the bounded Supervisor next_action field "
            "(tutor->remediate, planner->replan), not the LLM's free-form mode label."
        ),
        "rows": rows,
        "summary": {variant: _summary(rows, variant) for variant in VARIANTS},
        "judge_rows": raw.get("judge_rows") or [],
        "conditions": raw.get("conditions") or {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    result = build(args.source)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
