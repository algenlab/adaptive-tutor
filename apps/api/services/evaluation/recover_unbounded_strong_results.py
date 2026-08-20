"""Replace cap-affected system/Judge rows without rerunning unaffected samples."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path

from services.evaluation.production_comparison import TaskCard, _atomic_write, _judge_pair
from services.evaluation.strong_benchmark import STRONG_EPISODES


VARIANTS = ("single_agent_memory", "upgraded_adaptive_tutor")


async def recover(source: Path, replacement_path: Path, output: Path) -> dict:
    artifact = json.loads(source.read_text(encoding="utf-8"))
    replacement = json.loads(replacement_path.read_text(encoding="utf-8"))
    if replacement.get("status") != "complete":
        raise RuntimeError("The unbounded replacement task is not complete")
    task_id = replacement["episode"]["task_id"]
    variant = replacement["variant"]
    artifact["results"] = [
        replacement if (
            (item.get("episode") or {}).get("task_id") == task_id
            and item.get("variant") == variant
        ) else item
        for item in artifact.get("results") or []
    ]
    if len(artifact["results"]) != 48:
        raise RuntimeError("Expected exactly 48 system results")

    by_key: dict[str, dict] = {}
    for item in artifact["results"]:
        by_key.setdefault(item["episode"]["task_id"], {})[item["variant"]] = item
    episode_by_id = {episode.task_id: episode for episode in STRONG_EPISODES}
    retry_ids = ("cross_session-04", "rag_recovery-01")

    from services.llm.router import get_llm_client
    client = get_llm_client("fast")
    semaphore = asyncio.Semaphore(2)

    async def judge(task: str) -> dict:
        episode = episode_by_id[task]
        previous = next(item for item in artifact["judge_rows"] if item["task_id"] == task)
        pair = by_key[task]
        single = str((pair[VARIANTS[0]].get("row") or {}).get("final_answer") or "")
        adaptive = str((pair[VARIANTS[1]].get("row") or {}).get("final_answer") or "")
        adaptive_first = bool(previous["adaptive_first"])
        answers = {"A": adaptive if adaptive_first else single, "B": single if adaptive_first else adaptive}
        card = TaskCard(
            task_id=task, family=episode.family, topic=episode.topic,
            goal=f"Continue learning {episode.topic} and address {episode.relevant_error}",
            topic_id=task, mastery_before=.35, error_type=episode.relevant_error,
            preference=episode.preference, answer_correct=episode.answer_correct,
            expected_action=episode.expected_action,
        )
        result = await _judge_pair(client, card, answers, semaphore)
        return {
            "task_id": task, "ok": result.get("ok", False),
            "scores": result.get("scores") or {}, "adaptive_first": adaptive_first,
            "usage": result.get("usage") or {}, "unbounded_recovery": True,
            "error_type": result.get("error_type"),
        }

    recovered = await asyncio.gather(*(judge(task) for task in retry_ids))
    recovered_by_id = {item["task_id"]: item for item in recovered}
    artifact["judge_rows"] = [
        recovered_by_id.get(item["task_id"], item) for item in artifact["judge_rows"]
    ]
    artifact["benchmark_version"] = "adaptive_tutor_strong_longitudinal_24x2_unbounded_recovery_v2"
    artifact["recovery"] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "system_rows_replaced": [f"{task_id}:{variant}"],
        "judge_rows_retried": list(retry_ids),
        "token_limits": None,
        "unaffected_system_rows_reused": 47,
    }
    artifact["status"] = "complete"
    _atomic_write(output, artifact)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    result = asyncio.run(recover(args.source, args.replacement, args.output))
    print(json.dumps({
        "status": result["status"],
        "recovery": result["recovery"],
        "recovered_judges": [
            item for item in result["judge_rows"] if item.get("unbounded_recovery")
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
