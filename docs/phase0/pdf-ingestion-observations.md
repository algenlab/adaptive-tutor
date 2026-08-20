# PDF ingestion observations and regression fixtures (pre-hardening baseline)

Date: 2026-08-11  
Purpose: establish evidence for PDF ingestion capability before claiming
course-RAG support beyond simple text PDFs. Downloaded fixture binaries live
only in ignored `.data/fixtures/`; this document stores no copyrighted content.

This is the historical baseline captured before the subsequent PDF/RAG
hardening work. Current behavior, fixture re-runs, benchmark data and operating
commands are documented in [pdf-rag-hardening.md](pdf-rag-hardening.md).

## Executed code path

For a local `.pdf`, `services.ingestion.document_loader.extract_content()`
attempts this availability-driven cascade:

1. Crawl4AI through a `file://` URL, returning its raw Markdown if installed
   and successful.
2. Marker PDF conversion if Crawl4AI is unavailable and Marker is installed.
3. `pypdf.PdfReader(...).pages[*].extract_text()` as the final fallback.

The current Windows development environment has neither Crawl4AI nor Marker,
so all tests below used the `pypdf` text fallback. This returned text is then
passed to `_markdown_to_tree()`; it is not necessarily semantic Markdown.

## Fixture results

| Fixture | Source / feature | Observed result | Conclusion |
| --- | --- | --- | --- |
| `pca-svm-lecture-notes.pdf` | 2.3 KB local Phase 0 text fixture | 907 extracted characters; root plus one content node; no figures or tables. | Validates only the simple, short text path. |
| `cs229_livenotes_lecture14-pca.pdf` | Stanford CS229 public PCA live notes; handwritten/image-heavy | 6.28 MB input; `pypdf` extracted 7 characters. | Current fallback cannot ingest image-only/handwritten PDFs. |
| `cs229-notes3.pdf` | Stanford CS229 public SVM notes; 25 pages and 34 embedded images reported by PyPDF | 42,140 extracted characters; zero Markdown headings or image markers; zero blank-line runs; tree builder produced one 42,140-character content node plus a structural root. | Text is searchable, but figures are not semantically represented and content is over-large for retrieval. |
| `2401.17711.pdf` | Public paper containing a visible machine-learning hyperparameter table | Table title and cells were emitted as a flat text sequence; no Markdown table structure. Three non-empty tree nodes still ranged from 8,196 to 17,039 characters. | Current fallback loses table row/column semantics and still produces over-large sections. |

Public source locations: Stanford's [course materials](https://cs229.stanford.edu/materials.html-withcomments),
the [PCA live-notes directory](https://cs229.stanford.edu/livenotes2020spring/),
and [arXiv 2401.17711](https://arxiv.org/pdf/2401.17711).

## Root cause in the baseline splitter

At the time of this observation, `_markdown_to_tree()` used heading-based tree construction only for explicit
ATX Markdown headings (`#`, `##`, and so on). For fallback text it calls
`_split_into_paragraphs()`, whose current implementation begins by splitting
only on double newlines. `pypdf` output for the SVM fixture had no double blank
line boundary, so it became one paragraph. A single paragraph already larger
than the 500-token target was not recursively split by that implementation.

## Baseline product-claim boundary

At this baseline, the codebase could truthfully claim short, text-based PDF ingestion. It
could not yet claim reliable scanned-PDF OCR, chart understanding, table
structure preservation, or robust long-PDF chunking on this Windows setup.

## Required hardening before a document-heavy demo

1. Install and pin a layout-aware PDF-to-Markdown backend, then persist which
   backend processed each job.
2. Measure text density, headings, image count, and longest paragraph after
   extraction. Route low-text/image-heavy pages to OCR and mark failures rather
   than silently accepting unusable content.
3. Apply a true recursive token-limited splitter with overlap when headings are
   absent; reject an individual content node above the retrieval limit.
4. Extract tables into Markdown/structured rows plus nearby caption/context.
5. Create image descriptions/OCR text anchored to the containing page or
   section for image-heavy course notes.
6. Re-run all four fixtures after each change and record node count, maximum
   node size, text coverage, table fidelity, and image-caption coverage.
