"""Regression coverage for PDF quality gating and token-bounded tree chunks."""

import uuid

from services.ingestion.pdf_quality import assess_pdf_extraction
from services.parser.pdf import MAX_NODE_TOKENS, _count_tokens, _markdown_to_tree, split_text_to_nodes


def test_low_text_image_heavy_pdf_is_blocked():
    report = assess_pdf_extraction(
        page_count=7,
        extracted_characters=7,
        embedded_image_count=12,
        has_semantic_headings=False,
    )

    assert not report.passed
    assert report.blocking_reason == "insufficient_extractable_text"
    assert "image_heavy_or_scanned_pdf" in report.warnings


def test_text_pdf_passes_but_reports_missing_semantic_headings():
    report = assess_pdf_extraction(
        page_count=10,
        extracted_characters=16000,
        embedded_image_count=3,
        has_semantic_headings=False,
    )

    assert report.passed
    assert "no_markdown_headings_detected" in report.warnings


def test_unavailable_pdf_metadata_is_a_warning_not_evidence_of_a_scan():
    report = assess_pdf_extraction(
        page_count=1,
        extracted_characters=90,
        inspection_available=False,
    )

    assert report.passed
    assert "pdf_metadata_inspection_unavailable" in report.warnings


def test_recursive_split_preserves_tail_and_hard_token_limit():
    text = " ".join(f"Sentence {index} explains support vectors and margins." for index in range(600))
    chunks = split_text_to_nodes(text, max_tokens=100, overlap_tokens=15)

    assert len(chunks) > 10
    assert max(_count_tokens(chunk) for chunk in chunks) <= 100
    assert "Sentence 0" in chunks[0]
    assert "Sentence 599" in chunks[-1]


def test_numbered_pypdf_headings_and_long_sections_become_bounded_nodes():
    long_body = " ".join("Margin theory explains support vectors." for _ in range(500))
    text = f"1 Margins: Intuition\n{long_body}\n2 Kernels\n{long_body}"

    nodes = _markdown_to_tree(text, uuid.uuid4(), "svm.pdf")
    content_nodes = [node for node in nodes if node.content]

    assert any(node.title == "Margins: Intuition" for node in nodes)
    assert any(node.title == "Kernels" for node in nodes)
    assert len(content_nodes) > 4
    assert max(_count_tokens(node.content or "") for node in content_nodes) <= MAX_NODE_TOKENS
