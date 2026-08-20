"""Facet-quota retrieval on top of global RRF ranking.

RRF rewards documents seen by several query variants, but a strong result for
one facet can crowd every other facet out of a small top-K.  This strategy
reserves at most one slot per deterministic query facet, then fills remaining
slots with the global RRF order.  It is intentionally opt-in until evaluated.
"""

from __future__ import annotations

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from services.search.hybrid import decompose_search_query, hybrid_search
from services.search.rag_fusion import rag_fusion_search


async def facet_coverage_search(
    db: AsyncSession,
    course_id: uuid.UUID,
    query: str,
    *,
    limit: int = 5,
    n_variants: int = 3,
    include_llm_variants: bool = True,
) -> list[dict]:
    """Return a top-K with explicit deterministic-facet coverage when possible."""
    if limit <= 0:
        return []

    facets = decompose_search_query(query, max_facets=min(4, max(1, limit - 1)))
    # Ask global RRF for extra candidates: quota-selected docs need not be in
    # its first K, but remain grounded in the same course index.
    global_results = await rag_fusion_search(
        db,
        course_id,
        query,
        limit=max(limit * 3, 12),
        n_variants=n_variants,
        include_llm_variants=include_llm_variants,
    )

    selected: list[dict] = []
    selected_ids: set[str] = set()
    for facet in facets:
        facet_results = await hybrid_search(db, course_id, facet, limit=3)
        candidate = next(
            (item for item in facet_results if str(item.get("id") or "") not in selected_ids),
            None,
        )
        if candidate is None:
            continue
        item = dict(candidate)
        item["facet_guarantee"] = facet
        item["facet_strategy"] = "quota"
        selected.append(item)
        selected_ids.add(str(item["id"]))
        if len(selected) >= limit:
            return selected

    for candidate in global_results:
        doc_id = str(candidate.get("id") or "")
        if not doc_id or doc_id in selected_ids:
            continue
        item = dict(candidate)
        item["facet_strategy"] = "global_rrf_fill"
        selected.append(item)
        selected_ids.add(doc_id)
        if len(selected) >= limit:
            break
    return selected
