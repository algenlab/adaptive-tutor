"""Human-reviewable retrieval benchmark for single query, RRF and facet quota."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.content import CourseContentTree
from services.evaluation.eval_retrieval import RetrievalCase, _score_retrieval_documents


def _annotations_path() -> Path:
    return Path(__file__).resolve().parents[4] / "evals" / "retrieval_cs229_v1" / "annotations.json"


def load_retrieval_annotations(path: Path | None = None) -> dict[str, Any]:
    """Load reviewed selectors; they intentionally do not contain runtime UUIDs."""
    return json.loads((path or _annotations_path()).read_text(encoding="utf-8"))


async def build_cases_from_annotations(
    db: AsyncSession,
    course_id: uuid.UUID,
    annotations: dict[str, Any],
) -> list[RetrievalCase]:
    """Resolve source-file/content anchors into the current course's node IDs."""
    result = await db.execute(
        select(CourseContentTree).where(CourseContentTree.course_id == course_id)
    )
    nodes = result.scalars().all()
    cases: list[RetrievalCase] = []
    for item in annotations.get("cases", []):
        relevant: set[str] = set()
        for selector in item.get("relevant", []):
            source_file = str(selector["source_file"])
            phrases = [str(value).lower() for value in selector.get("contains_all", [])]
            title_equals = str(selector.get("title_equals") or "").lower()
            title_contains = [str(value).lower() for value in selector.get("title_contains_all", [])]
            matches = []
            for node in nodes:
                if node.source_file != source_file:
                    continue
                haystack = f"{node.title or ''}\n{node.content or ''}".lower()
                title = str(node.title or "").lower()
                if (
                    all(phrase in haystack for phrase in phrases)
                    and (not title_equals or title == title_equals)
                    and all(phrase in title for phrase in title_contains)
                ):
                    matches.append(str(node.id))
            max_matches = selector.get("max_matches")
            if max_matches is not None:
                matches = matches[:int(max_matches)]
            if not matches:
                raise ValueError(
                    f"Annotation {item.get('id')} has no matching node for {source_file}: {phrases}"
                )
            relevant.update(matches)
        if not relevant:
            raise ValueError(f"Annotation {item.get('id')} has no relevant node selectors")
        cases.append(RetrievalCase(
            query=str(item["query"]),
            course_id=course_id,
            relevant_node_ids=sorted(relevant),
            description=str(item.get("description") or item.get("id") or ""),
        ))
    return cases


async def _search_variant(
    db: AsyncSession,
    case: RetrievalCase,
    variant: str,
    k: int,
) -> list[dict]:
    if variant == "single_query":
        from services.search.hybrid import hybrid_search
        return await hybrid_search(db, case.course_id, case.query, limit=k)
    if variant == "rrf":
        from services.search.rag_fusion import rag_fusion_search
        return await rag_fusion_search(
            db, case.course_id, case.query, limit=k, include_llm_variants=False,
        )
    if variant == "rrf_facet_quota":
        from services.search.facet_coverage import facet_coverage_search
        return await facet_coverage_search(
            db, case.course_id, case.query, limit=k, include_llm_variants=False,
        )
    if variant == "adaptive":
        from services.search.adaptive import adaptive_rag_search
        return await adaptive_rag_search(
            db, case.course_id, case.query, limit=k, include_llm_variants=False,
        )
    raise ValueError(f"Unknown retrieval variant: {variant}")


async def run_retrieval_benchmark(
    db: AsyncSession,
    course_id: uuid.UUID,
    *,
    k: int = 5,
    annotations_path: Path | None = None,
) -> dict[str, Any]:
    """Compare all variants on identical human-reviewed relevance anchors."""
    annotations = load_retrieval_annotations(annotations_path)
    cases = await build_cases_from_annotations(db, course_id, annotations)
    variants: dict[str, Any] = {}
    for variant in ("single_query", "rrf", "rrf_facet_quota", "adaptive"):
        per_case = []
        for case in cases:
            results = await _search_variant(db, case, variant, k)
            score = _score_retrieval_documents(results, set(case.relevant_node_ids), k)
            score.query = case.query
            per_case.append(score)
        total = len(per_case)
        variants[variant] = {
            "recall_at_k": round(sum(item.recall_at_k for item in per_case) / total, 4) if total else 0.0,
            "precision_at_k": round(sum(item.precision_at_k for item in per_case) / total, 4) if total else 0.0,
            "mrr": round(sum(item.reciprocal_rank for item in per_case) / total, 4) if total else 0.0,
            "ndcg_at_k": round(sum(item.ndcg_at_k for item in per_case) / total, 4) if total else 0.0,
            "per_case": [asdict(item) for item in per_case],
        }
    return {
        "dataset_version": annotations.get("version"),
        "annotation_count": len(cases),
        "k": k,
        "llm_query_rewrites": "disabled for reproducibility",
        "variants": variants,
    }


async def _cli(course_id: str, k: int) -> None:
    from database import async_session

    async with async_session() as db:
        result = await run_retrieval_benchmark(db, uuid.UUID(course_id), k=k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":  # pragma: no cover - local benchmark entrypoint
    parser = argparse.ArgumentParser()
    parser.add_argument("--course-id", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(_cli(args.course_id, args.k))
