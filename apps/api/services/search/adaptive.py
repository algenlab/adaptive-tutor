"""Evidence-calibrated routing between focused and multi-query RAG search."""

from __future__ import annotations

import re
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from services.search.hybrid import hybrid_search
from services.search.rag_fusion import rag_fusion_search


_MULTI_ASPECT_PATTERN = re.compile(
    r"\b(and|or|versus|vs\.?|compare|comparison|difference|relationship|between)\b|[;；]",
    re.IGNORECASE,
)


def should_use_multi_query(query: str) -> bool:
    """Use RRF only when the wording asks for multiple retrieval aspects.

    A long focused question is not itself a reason to rewrite it.  The public
    learning-question benchmark showed that broadening every question can move
    a strong original-query hit below weaker facet hits.
    """
    normalized = " ".join((query or "").split())
    if not normalized:
        return False
    return bool(_MULTI_ASPECT_PATTERN.search(normalized) or normalized.count("?") > 1)


async def adaptive_rag_search(
    db: AsyncSession,
    course_id: uuid.UUID,
    query: str,
    *,
    limit: int = 5,
    course_context: str = "",
    include_llm_variants: bool = True,
) -> list[dict]:
    """Choose focused hybrid or RRF based on an inspectable query rule."""
    if should_use_multi_query(query):
        documents = await rag_fusion_search(
            db,
            course_id,
            query,
            limit=limit,
            course_context=course_context,
            include_llm_variants=include_llm_variants,
        )
        strategy = "multi_query_rrf"
    else:
        documents = await hybrid_search(db, course_id, query, limit=limit)
        strategy = "focused_hybrid"
    return [{**document, "retrieval_strategy": strategy} for document in documents]
