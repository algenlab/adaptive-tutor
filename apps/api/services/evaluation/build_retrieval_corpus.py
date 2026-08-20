"""Build the local public-PDF course used by ``retrieval_cs229_v1``."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from models.content import CourseContentTree
from models.course import Course
from services.ingestion.document_loader_formats import _extract_pdf_fallback
from services.ingestion.pdf_quality import inspect_pdf_extraction
from services.parser.pdf import _count_tokens, _markdown_to_tree

CORPUS_NAME = "RAG Evaluation - CS229 Public PDFs"
CORPUS_FILES = (
    "stanford-cs229-svm-notes.pdf",
    "arxiv-pca-tutorial-1906.03148.pdf",
    "arxiv-svr-table-2401.17711.pdf",
)


async def build_retrieval_corpus(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    fixtures_dir: Path,
) -> tuple[Course, list[dict]]:
    """Rebuild a dedicated local evaluation course from checked fixture names."""
    course_result = await db.execute(
        select(Course).where(Course.user_id == user_id, Course.name == CORPUS_NAME)
    )
    course = course_result.scalar_one_or_none()
    if course is None:
        course = Course(
            user_id=user_id,
            name=CORPUS_NAME,
            description="Local public-PDF corpus for reproducible retrieval evaluation.",
        )
        db.add(course)
        await db.flush()

    await db.execute(delete(CourseContentTree).where(CourseContentTree.course_id == course.id))
    reports: list[dict] = []
    for filename in CORPUS_FILES:
        path = fixtures_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing retrieval fixture: {path}")
        _title, text = _extract_pdf_fallback(str(path))
        quality = inspect_pdf_extraction(str(path), text)
        if not quality.passed:
            raise ValueError(f"Fixture did not pass PDF quality gate: {filename}: {quality.to_dict()}")
        nodes = _markdown_to_tree(text, course.id, filename)
        for node in nodes:
            node.source_type = "file"
            node.source_file = filename
            node.content_category = "textbook"
            db.add(node)
        reports.append({
            "file": filename,
            "quality": quality.to_dict(),
            "nodes": len(nodes),
            "max_node_tokens": max((_count_tokens(node.content or "") for node in nodes), default=0),
        })
    await db.commit()
    return course, reports


async def _cli(user_id: str, fixtures_dir: str) -> None:
    from database import async_session

    async with async_session() as db:
        course, reports = await build_retrieval_corpus(
            db, user_id=uuid.UUID(user_id), fixtures_dir=Path(fixtures_dir),
        )
    print({"course_id": str(course.id), "reports": reports})


if __name__ == "__main__":  # pragma: no cover - local data-preparation entrypoint
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--fixtures-dir", default=".data/fixtures")
    args = parser.parse_args()
    asyncio.run(_cli(args.user_id, args.fixtures_dir))
