"""PaddleOCR-VL cloud worker for scanned course documents.

The worker follows PaddleOCR's asynchronous job API, but keeps all provider
details behind a small, testable contract.  It never persists the bearer token
or signed result URLs in course content.  Durable local artifacts are written
under the ignored OCR artifact directory; the content tree stores only their
relative paths and structural evidence.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Mapping
from urllib.parse import urlparse

import requests

from config import settings

logger = logging.getLogger(__name__)


class PaddleOCRConfigurationError(RuntimeError):
    """Raised when an OCR fallback is needed but has not been configured."""


class PaddleOCRServiceError(RuntimeError):
    """Raised for provider failures without exposing sensitive response data."""


@dataclass(frozen=True)
class PaddleOCRConfig:
    api_token: str
    job_url: str
    model: str
    timeout_seconds: int
    poll_interval_seconds: float
    artifact_dir: Path
    use_doc_orientation_classify: bool = True
    use_doc_unwarping: bool = False
    use_chart_recognition: bool = True

    @classmethod
    def from_settings(cls) -> "PaddleOCRConfig":
        return cls(
            api_token=settings.paddleocr_api_token,
            job_url=settings.paddleocr_job_url,
            model=settings.paddleocr_model,
            timeout_seconds=settings.paddleocr_timeout_seconds,
            poll_interval_seconds=settings.paddleocr_poll_interval_seconds,
            artifact_dir=Path(settings.paddleocr_artifact_dir),
            use_doc_orientation_classify=settings.paddleocr_use_doc_orientation_classify,
            use_doc_unwarping=settings.paddleocr_use_doc_unwarping,
            use_chart_recognition=settings.paddleocr_use_chart_recognition,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.api_token.strip())


@dataclass(frozen=True)
class OCRPageResult:
    page_number: int
    markdown: str
    image_artifacts: tuple[str, ...] = ()
    visual_evidence: tuple[dict[str, str], ...] = ()
    table_count: int = 0
    figure_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OCRDocumentResult:
    markdown: str
    pages: tuple[OCRPageResult, ...]
    artifact_dir: str
    provider_job_id: str
    model: str

    def provenance(self) -> dict[str, Any]:
        return {
            "backend": "paddleocr_vl",
            "model": self.model,
            "job_id": self.provider_job_id,
            "artifact_dir": self.artifact_dir,
            "page_count": len(self.pages),
            "table_count": sum(page.table_count for page in self.pages),
            "figure_count": sum(page.figure_count for page in self.pages),
            "pages": [
                {
                    "page_number": page.page_number,
                    "table_count": page.table_count,
                    "figure_count": page.figure_count,
                    "image_artifacts": list(page.image_artifacts),
                    "visual_evidence": list(page.visual_evidence),
                }
                for page in self.pages
            ],
        }


_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_SAFE_SUFFIX_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_VISUAL_TERMS = ("chart", "figure", "diagram", "formula", "table")


def _is_http_url(value: str) -> bool:
    return urlparse(value).scheme in {"http", "https"}


def _safe_artifact_name(url: str, index: int) -> str:
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        suffix = ".bin"
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return f"asset_{index:03d}_{digest}{suffix}"


def _markdown_table_count(markdown: str) -> int:
    lines = markdown.splitlines()
    return sum(1 for index in range(len(lines) - 1) if "|" in lines[index] and _TABLE_SEPARATOR_RE.match(lines[index + 1]))


def _text_preview(value: Any, *, limit: int = 280) -> str:
    if not isinstance(value, str):
        return ""
    compact = " ".join(value.split())
    return compact[:limit]


def _collect_visual_evidence(value: Any, path: tuple[str, ...] = ()) -> list[dict[str, str]]:
    """Keep provider-supplied chart/figure/formula text without inventing a caption."""
    evidence: list[dict[str, str]] = []
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key)
            lowered = key.lower()
            next_path = (*path, lowered)
            if any(term in lowered for term in _VISUAL_TERMS):
                preview = _text_preview(nested)
                if preview and not _is_http_url(preview):
                    evidence.append({"kind": next((term for term in _VISUAL_TERMS if term in lowered), "visual"), "text": preview})
            evidence.extend(_collect_visual_evidence(nested, next_path))
    elif isinstance(value, list):
        for nested in value:
            evidence.extend(_collect_visual_evidence(nested, path))
    elif path and any(term in ".".join(path) for term in _VISUAL_TERMS):
        preview = _text_preview(value)
        if preview and not _is_http_url(preview):
            evidence.append({"kind": next((term for term in _VISUAL_TERMS if term in ".".join(path)), "visual"), "text": preview})

    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in evidence:
        marker = (item["kind"], item["text"])
        if marker not in seen:
            seen.add(marker)
            deduped.append(item)
    return deduped[:8]


def _redact_remote_urls(value: Any) -> Any:
    """Do not retain expiring provider URLs in durable OCR layout artifacts."""
    if isinstance(value, Mapping):
        return {str(key): _redact_remote_urls(nested) for key, nested in value.items()}
    if isinstance(value, list):
        return [_redact_remote_urls(nested) for nested in value]
    if isinstance(value, str) and _is_http_url(value):
        return "[remote artifact URL redacted]"
    return value


def _redact_remote_markdown_images(markdown: str) -> str:
    """Do not leave signed provider image URLs in persisted OCR Markdown."""
    def replace(match: re.Match[str]) -> str:
        alt_text, reference = match.groups()
        if _is_http_url(reference.strip()):
            return f"![{alt_text}](#ocr-artifact-unavailable)"
        return match.group(0)

    return _MARKDOWN_IMAGE_RE.sub(replace, markdown)


class PaddleOCRClient:
    """Blocking HTTP client wrapped by an async method for the ingestion pipeline."""

    def __init__(self, config: PaddleOCRConfig | None = None) -> None:
        self.config = config or PaddleOCRConfig.from_settings()

    async def parse(
        self,
        *,
        file_path: str | None = None,
        file_url: str | None = None,
        artifact_id: str,
    ) -> OCRDocumentResult:
        return await asyncio.to_thread(
            self._parse_sync,
            file_path=file_path,
            file_url=file_url,
            artifact_id=artifact_id,
        )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"bearer {self.config.api_token}"}

    def _optional_payload(self) -> dict[str, bool]:
        return {
            "useDocOrientationClassify": self.config.use_doc_orientation_classify,
            "useDocUnwarping": self.config.use_doc_unwarping,
            "useChartRecognition": self.config.use_chart_recognition,
        }

    def _submit_job(self, *, file_path: str | None, file_url: str | None) -> str:
        if not self.config.is_configured:
            raise PaddleOCRConfigurationError(
                "PaddleOCR fallback is not configured. Set PADDLEOCR_API_TOKEN to enable scanned-PDF parsing."
            )
        if file_url:
            response = requests.post(
                self.config.job_url,
                headers={**self._headers(), "Content-Type": "application/json"},
                json={
                    "fileUrl": file_url,
                    "model": self.config.model,
                    "optionalPayload": self._optional_payload(),
                },
                timeout=(10, 60),
            )
        elif file_path:
            path = Path(file_path)
            if not path.is_file():
                raise PaddleOCRServiceError("OCR source file is no longer available on disk.")
            with path.open("rb") as stream:
                response = requests.post(
                    self.config.job_url,
                    headers=self._headers(),
                    data={
                        "model": self.config.model,
                        "optionalPayload": json.dumps(self._optional_payload()),
                    },
                    files={"file": stream},
                    timeout=(10, 120),
                )
        else:
            raise PaddleOCRServiceError("OCR requires a local PDF path or an HTTP(S) PDF URL.")

        if response.status_code != 200:
            raise PaddleOCRServiceError(f"PaddleOCR job submission failed with HTTP {response.status_code}.")
        try:
            job_id = str(response.json()["data"]["jobId"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PaddleOCRServiceError("PaddleOCR response did not include a job id.") from exc
        if not job_id:
            raise PaddleOCRServiceError("PaddleOCR returned an empty job id.")
        return job_id

    def _wait_for_jsonl_url(self, job_id: str) -> str:
        deadline = time.monotonic() + max(1, self.config.timeout_seconds)
        while time.monotonic() < deadline:
            response = requests.get(f"{self.config.job_url}/{job_id}", headers=self._headers(), timeout=(10, 60))
            if response.status_code != 200:
                raise PaddleOCRServiceError(f"PaddleOCR job polling failed with HTTP {response.status_code}.")
            try:
                payload = response.json()["data"]
                state = str(payload["state"]).lower()
            except (KeyError, TypeError, ValueError) as exc:
                raise PaddleOCRServiceError("PaddleOCR job status response was malformed.") from exc
            if state == "done":
                try:
                    result_url = str(payload["resultUrl"]["jsonUrl"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise PaddleOCRServiceError("Completed PaddleOCR job did not expose a JSONL result URL.") from exc
                if not _is_http_url(result_url):
                    raise PaddleOCRServiceError("PaddleOCR returned a non-HTTP(S) JSONL result URL.")
                return result_url
            if state == "failed":
                # Provider messages may include file names or implementation details;
                # retain a safe terminal reason rather than persisting the raw body.
                raise PaddleOCRServiceError("PaddleOCR reported that document parsing failed.")
            if state not in {"pending", "running"}:
                raise PaddleOCRServiceError(f"PaddleOCR returned an unknown job state: {state!r}.")
            time.sleep(max(0.1, self.config.poll_interval_seconds))
        raise PaddleOCRServiceError("PaddleOCR job timed out before producing a result.")

    def _download_artifact(self, url: str, directory: Path, index: int) -> str | None:
        if not _is_http_url(url):
            return None
        try:
            response = requests.get(url, timeout=(10, 60))
            if response.status_code != 200:
                return None
            content_length = int(response.headers.get("content-length", "0") or 0)
            if content_length > 8 * 1024 * 1024:
                logger.warning("Skipping OCR artifact above 8 MiB")
                return None
            content = response.content
            if len(content) > 8 * 1024 * 1024:
                logger.warning("Skipping OCR artifact above 8 MiB after download")
                return None
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / _safe_artifact_name(url, index)
            destination.write_bytes(content)
            return str(destination)
        except (requests.RequestException, OSError, ValueError):
            logger.warning("Could not persist PaddleOCR visual artifact", exc_info=True)
            return None

    def _parse_jsonl(self, jsonl: str, artifact_dir: Path) -> tuple[OCRPageResult, ...]:
        pages: list[OCRPageResult] = []
        page_number = 0
        for raw_line in jsonl.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                result = record.get("result", record)
                layouts = result.get("layoutParsingResults", [])
            except (json.JSONDecodeError, AttributeError, TypeError) as exc:
                raise PaddleOCRServiceError("PaddleOCR JSONL result contained an invalid page record.") from exc
            if not isinstance(layouts, list):
                raise PaddleOCRServiceError("PaddleOCR JSONL result has no layoutParsingResults list.")
            for layout in layouts:
                if not isinstance(layout, Mapping):
                    continue
                page_number += 1
                markdown_value = layout.get("markdown", {})
                markdown = str(markdown_value.get("text", "") if isinstance(markdown_value, Mapping) else "").strip()
                image_sources: list[tuple[str, str]] = []
                if isinstance(markdown_value, Mapping) and isinstance(markdown_value.get("images"), Mapping):
                    image_sources.extend(
                        (str(name), str(value)) for name, value in markdown_value["images"].items()
                    )
                if isinstance(layout.get("outputImages"), Mapping):
                    image_sources.extend(
                        (str(name), str(value)) for name, value in layout["outputImages"].items()
                    )

                page_dir = artifact_dir / f"page_{page_number:03d}"
                local_references: dict[str, str] = {}
                artifacts: list[str] = []
                seen_urls: set[str] = set()
                for index, (reference, asset_url) in enumerate(image_sources, start=1):
                    if asset_url in seen_urls:
                        continue
                    seen_urls.add(asset_url)
                    artifact = self._download_artifact(asset_url, page_dir, index)
                    if artifact is None:
                        continue
                    artifacts.append(artifact)
                    local_references[reference] = artifact
                    # Providers may emit either the logical Markdown image
                    # name or the signed URL as the actual image reference.
                    local_references[asset_url] = artifact
                for reference, artifact in local_references.items():
                    markdown = markdown.replace(f"]({reference})", f"]({artifact})")
                markdown = _redact_remote_markdown_images(markdown)
                visual_evidence = _collect_visual_evidence(layout)
                appendix = ""
                if visual_evidence:
                    appendix = "\n\n## OCR visual evidence\n" + "\n".join(
                        f"- {item['kind']}: {item['text']}" for item in visual_evidence
                    )
                page_markdown = f"<!-- opentutor:page={page_number} -->\n# Page {page_number}\n\n{markdown}{appendix}".strip()
                page_dir.mkdir(parents=True, exist_ok=True)
                (page_dir / "page.md").write_text(page_markdown + "\n", encoding="utf-8")
                (page_dir / "layout.json").write_text(
                    json.dumps(_redact_remote_urls(layout), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                pages.append(OCRPageResult(
                    page_number=page_number,
                    markdown=page_markdown,
                    image_artifacts=tuple(artifacts),
                    visual_evidence=tuple(visual_evidence),
                    table_count=_markdown_table_count(markdown),
                    figure_count=len(artifacts),
                ))
        if not pages:
            raise PaddleOCRServiceError("PaddleOCR completed without any parseable pages.")
        return tuple(pages)

    def _parse_sync(self, *, file_path: str | None, file_url: str | None, artifact_id: str) -> OCRDocumentResult:
        try:
            job_id = self._submit_job(file_path=file_path, file_url=file_url)
            jsonl_url = self._wait_for_jsonl_url(job_id)
            response = requests.get(jsonl_url, timeout=(10, 120))
            if response.status_code != 200:
                raise PaddleOCRServiceError(f"PaddleOCR result download failed with HTTP {response.status_code}.")
            artifact_dir = self.config.artifact_dir / _SAFE_SUFFIX_RE.sub("_", artifact_id)
            pages = self._parse_jsonl(response.text, artifact_dir)
            return OCRDocumentResult(
                markdown="\n\n".join(page.markdown for page in pages),
                pages=pages,
                artifact_dir=str(artifact_dir),
                provider_job_id=job_id,
                model=self.config.model,
            )
        except requests.RequestException as exc:
            raise PaddleOCRServiceError("PaddleOCR network request failed.") from exc


async def parse_pdf_with_paddleocr(
    *,
    file_path: str | None,
    file_url: str | None,
    artifact_id: str,
) -> OCRDocumentResult:
    """Convenience seam used by ingestion and easily replaced in regression tests."""
    return await PaddleOCRClient().parse(file_path=file_path, file_url=file_url, artifact_id=artifact_id)
