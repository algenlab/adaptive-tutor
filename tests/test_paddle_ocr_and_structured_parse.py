"""Regression tests for PaddleOCR fallback and typed PDF content nodes."""

import asyncio
import json
from pathlib import Path
import uuid
from unittest.mock import AsyncMock, patch

import pytest

from services.ingestion.ocr_paddle import (
    OCRDocumentResult,
    OCRPageResult,
    PaddleOCRClient,
    PaddleOCRConfig,
)
from services.ingestion.pdf_quality import assess_pdf_extraction
from services.ingestion.pipeline import run_ingestion_pipeline
from services.parser.pdf import MAX_NODE_TOKENS, _count_tokens, _markdown_to_tree


class _Response:
    def __init__(self, status_code=200, payload=None, text="", content=b"", headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
        self.content = content
        self.headers = headers or {}

    def json(self):
        return self._payload


def test_paddle_ocr_client_parses_jsonl_and_persists_safe_artifacts(monkeypatch, tmp_path):
    jsonl_url = "https://result.example/document.jsonl"
    image_url = "https://result.example/chart.png"
    jsonl = json.dumps({
        "result": {
            "layoutParsingResults": [{
                "markdown": {
                    "text": (
                        "## Hyperparameters\n\n"
                        "| parameter | value |\n| --- | --- |\n| C | 1 |\n\n"
                        "![validation chart](chart.png)\n"
                        "![provider output](https://result.example/inline.png)"
                    ),
                    "images": {"chart.png": image_url},
                },
                "chartResult": {"description": "The chart compares validation accuracy by C."},
            }]
        }
    })

    def fake_post(*_args, **_kwargs):
        return _Response(payload={"data": {"jobId": "job-123"}})

    def fake_get(url, **_kwargs):
        if url.endswith("/job-123"):
            return _Response(payload={"data": {"state": "done", "resultUrl": {"jsonUrl": jsonl_url}}})
        if url == jsonl_url:
            return _Response(text=jsonl)
        if url == image_url:
            return _Response(content=b"fake-image", headers={"content-length": "10"})
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr("services.ingestion.ocr_paddle.requests.post", fake_post)
    monkeypatch.setattr("services.ingestion.ocr_paddle.requests.get", fake_get)
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-test")
    client = PaddleOCRClient(PaddleOCRConfig(
        api_token="test-token",
        job_url="https://paddle.example/jobs",
        model="PaddleOCR-VL-1.6",
        timeout_seconds=5,
        poll_interval_seconds=0.01,
        artifact_dir=tmp_path / "artifacts",
    ))

    result = asyncio.run(client.parse(file_path=str(source), artifact_id="job/test"))

    assert "<!-- opentutor:page=1 -->" in result.markdown
    assert "OCR visual evidence" in result.markdown
    assert result.pages[0].table_count == 1
    assert result.pages[0].figure_count == 1
    assert Path(result.pages[0].image_artifacts[0]).is_file()
    assert image_url not in json.dumps(result.provenance())
    assert "test-token" not in json.dumps(result.provenance())
    assert image_url not in (Path(result.artifact_dir) / "page_001" / "layout.json").read_text(encoding="utf-8")
    assert "https://result.example/inline.png" not in result.markdown
    assert "#ocr-artifact-unavailable" in result.markdown


def test_ocr_markdown_creates_page_aware_table_figure_formula_and_chart_nodes():
    rows = "\n".join(f"| row {index} | support vector margin value {index} |" for index in range(90))
    markdown = (
        "<!-- opentutor:page=3 -->\n# Page 3\n## Results\n"
        "Table 1: validation outcomes\n"
        "| name | explanation |\n| --- | --- |\n"
        f"{rows}\n\n"
        "![margin plot](local-chart.png)\n\n"
        "$$w^T x + b = 0$$\n\n"
        "## OCR visual evidence\n"
        "- chart: The line chart shows validation accuracy increasing with C."
    )

    nodes = _markdown_to_tree(markdown, uuid.uuid4(), "scanned-svm.pdf")
    table_nodes = [node for node in nodes if (node.metadata_ or {}).get("content_type") == "table"]
    figure_nodes = [node for node in nodes if (node.metadata_ or {}).get("content_type") == "figure"]
    formula_nodes = [node for node in nodes if (node.metadata_ or {}).get("content_type") == "formula"]
    chart_nodes = [node for node in nodes if (node.metadata_ or {}).get("content_type") == "chart"]

    assert len(table_nodes) > 1
    assert all((node.metadata_ or {})["table"]["columns"] == ["name", "explanation"] for node in table_nodes)
    assert all((node.metadata_ or {})["source"]["page_number"] == 3 for node in table_nodes)
    assert max(_count_tokens(node.content or "") for node in table_nodes) <= MAX_NODE_TOKENS
    assert figure_nodes and formula_nodes and chart_nodes
    assert "validation accuracy" in (chart_nodes[0].content or "")


def test_oversized_single_table_row_is_preserved_in_bounded_continuations():
    long_comment = "support vector explanation " * 900
    markdown = (
        "<!-- opentutor:page=4 -->\n# Page 4\n## Notes\n"
        "| field | explanation |\n| --- | --- |\n"
        f"| C | {long_comment} |"
    )

    nodes = _markdown_to_tree(markdown, uuid.uuid4(), "wide-table.pdf")
    table_nodes = [node for node in nodes if (node.metadata_ or {}).get("content_type") == "table"]

    assert len(table_nodes) > 1
    assert all(_count_tokens(node.content or "") <= MAX_NODE_TOKENS for node in table_nodes)
    assert all((node.metadata_ or {})["table"]["row_continuation"] is True for node in table_nodes)
    assert all((node.metadata_ or {})["table"]["row_start"] == 1 for node in table_nodes)
    assert "support vector explanation" in " ".join(node.content or "" for node in table_nodes)


class _FakeDB:
    def add(self, _obj):
        return None

    async def flush(self):
        return None

    async def commit(self):
        return None

    async def rollback(self):
        return None


@pytest.mark.asyncio
async def test_scanned_pdf_quality_failure_uses_ocr_then_rechecks_output():
    bad_quality = assess_pdf_extraction(page_count=3, extracted_characters=0)
    good_quality = assess_pdf_extraction(page_count=3, extracted_characters=1200, has_semantic_headings=True)
    ocr_document = OCRDocumentResult(
        markdown="<!-- opentutor:page=1 -->\n# Page 1\nOCR text with enough recoverable content.",
        pages=(OCRPageResult(page_number=1, markdown="# Page 1\nOCR text", table_count=0),),
        artifact_dir=".data/ocr/job",
        provider_job_id="job-123",
        model="PaddleOCR-VL-1.6",
    )

    with (
        patch("services.ingestion.pipeline.extract_content", return_value="x"),
        patch("services.ingestion.pdf_quality.inspect_pdf_extraction", side_effect=[bad_quality, good_quality]),
        patch("services.ingestion.ocr_paddle.parse_pdf_with_paddleocr", AsyncMock(return_value=ocr_document)),
        patch("services.ingestion.pipeline._dispatch_content", AsyncMock(return_value={"content_tree": 2})),
    ):
        job = await run_ingestion_pipeline(
            db=_FakeDB(),
            user_id=uuid.uuid4(),
            course_id=uuid.uuid4(),
            file_path="C:/temporary/scanned.pdf",
            filename="scanned-notes.pdf",
        )

    assert job.status == "embedding"
    assert job.extracted_markdown == ocr_document.markdown
    assert job.dispatched_to["ocr"]["backend"] == "paddleocr_vl"
    assert job.dispatched_to["post_ocr_quality"]["passed"] is True
