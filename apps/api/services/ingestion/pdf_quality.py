"""PDF extraction quality gate used before content is dispatched to course RAG.

The gate does not pretend to OCR or understand figures.  Its job is narrower
and important: detect when a text extractor produced too little usable text,
persist an inspectable report, and prevent that document from silently becoming
empty or misleading RAG context.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


MIN_TEXT_CHARS_PER_PAGE = 80
MIN_TEXT_CHARS_ABSOLUTE = 300


@dataclass(frozen=True)
class PDFQualityReport:
    page_count: int
    extracted_characters: int
    characters_per_page: float
    embedded_image_count: int
    inspection_available: bool
    passed: bool
    blocking_reason: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_pdf_extraction(
    *,
    page_count: int,
    extracted_characters: int,
    embedded_image_count: int = 0,
    has_semantic_headings: bool = False,
    inspection_available: bool = True,
) -> PDFQualityReport:
    """Score extraction evidence independently of a specific PDF backend."""
    safe_pages = max(page_count, 1)
    chars_per_page = extracted_characters / safe_pages
    warnings: list[str] = []
    blocking_reason = None

    if not inspection_available:
        # A caller may have successfully extracted text through a remote or
        # mocked backend while the original file is no longer locally readable.
        # It would be incorrect to reinterpret missing page metadata as proof
        # of a scanned PDF.  Keep this visible, but only enforce the hard gate
        # when the PDF itself was inspectable.
        warnings.append("pdf_metadata_inspection_unavailable")
    elif extracted_characters < MIN_TEXT_CHARS_ABSOLUTE or chars_per_page < MIN_TEXT_CHARS_PER_PAGE:
        blocking_reason = "insufficient_extractable_text"
        warnings.append("low_text_density")
        if embedded_image_count:
            warnings.append("image_heavy_or_scanned_pdf")
    elif not has_semantic_headings:
        # Not a hard failure: the parser's numbered-heading and recursive
        # chunking fallback still produce usable RAG nodes, but the report
        # exposes that a layout-aware Markdown backend would be better.
        warnings.append("no_markdown_headings_detected")

    return PDFQualityReport(
        page_count=page_count,
        extracted_characters=extracted_characters,
        characters_per_page=round(chars_per_page, 2),
        embedded_image_count=embedded_image_count,
        inspection_available=inspection_available,
        passed=blocking_reason is None,
        blocking_reason=blocking_reason,
        warnings=tuple(warnings),
    )


def inspect_pdf_extraction(file_path: str, extracted_text: str) -> PDFQualityReport:
    """Inspect a local PDF with pypdf metadata plus the selected extractor text."""
    try:
        import pypdf

        reader = pypdf.PdfReader(file_path)
        image_count = 0
        for page in reader.pages:
            try:
                image_count += len(page.images)
            except (AttributeError, KeyError, TypeError, ValueError):
                # Image counting is enrichment only; it must never block an
                # otherwise usable text PDF.
                continue
        page_count = len(reader.pages)
    except (ImportError, OSError, ValueError, KeyError):
        # The pipeline already got some extracted content.  Do not fail solely
        # because optional inspection metadata cannot be read.
        page_count = 1
        image_count = 0
        inspection_available = False
    else:
        inspection_available = True

    compact = "".join((extracted_text or "").split())
    has_headings = any(
        line.lstrip().startswith("#")
        for line in (extracted_text or "").splitlines()
    )
    return assess_pdf_extraction(
        page_count=page_count,
        extracted_characters=len(compact),
        embedded_image_count=image_count,
        has_semantic_headings=has_headings,
        inspection_available=inspection_available,
    )


def quality_failure_message(report: PDFQualityReport) -> str:
    """Return a user-actionable terminal-job message, not a vague parse error."""
    return (
        "PDF extraction quality gate failed: too little selectable text was recovered "
        f"({report.extracted_characters} characters across {report.page_count} page(s), "
        f"{report.characters_per_page:.0f} characters/page). "
        "This is likely a scanned or image-heavy PDF. Upload a text-based version or enable an OCR/layout-aware PDF backend."
    )
