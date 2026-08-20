"""PDF parsing service using Marker → Markdown → content tree.

Enhanced with:
- Code-block-aware heading extraction (PageIndex pattern)
- Token counting with bottom-up accumulation (PageIndex)
- Tree thinning: merge small nodes into parents (PageIndex)
- No-heading fallback: paragraph splitting (Deep-Research separator pattern)

References:
- PageIndex: page_index_md.py extract_nodes_from_markdown(), tree_thinning_for_index()
- Deep-Research: text-splitter.ts recursive separators
- Marker (VikParuchuri/marker) for PDF → Markdown conversion
"""

import logging
import re
import uuid
import asyncio
from functools import partial

from models.content import CourseContentTree

logger = logging.getLogger(__name__)

# Tree thinning threshold (nodes with fewer total tokens get merged into parent)
MIN_NODE_TOKENS = 50
MAX_NODE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")
# A common pypdf output shape is ``1 Margins: Intuition`` rather than a
# Markdown heading.  Treat only title-like numbered lines as headings; a bare
# page number or ordinary numbered list item must remain content.
NUMBERED_HEADING_PATTERN = re.compile(
    r"^\s*(?P<number>\d+(?:\.\d+){0,4})[.)]?\s+(?P<title>[A-Z][^\n]{3,160})\s*$"
)
CODE_BLOCK_PATTERN = re.compile(r"^```")
PAGE_MARKER_PATTERN = re.compile(r"^\s*<!--\s*opentutor:page=(?P<page>\d+)\s*-->\s*$")
MARKDOWN_TABLE_SEPARATOR_PATTERN = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)
MARKDOWN_IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
DISPLAY_FORMULA_PATTERN = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
OCR_VISUAL_EVIDENCE_PATTERN = re.compile(
    r"^\s*-\s*(chart|figure|diagram|formula|table):\s*(.+)$", re.IGNORECASE
)


def _sanitize_title(title: str) -> str:
    """Strip newlines, collapse whitespace, and truncate titles."""
    title = title.replace("\n", " ").replace("\r", " ")
    title = re.sub(r"\s{2,}", " ", title).strip()
    return title[:120] if title else "Untitled"


def _source_metadata(page_number: int | None) -> dict | None:
    if page_number is None:
        return None
    return {"source": {"page_number": page_number}}

# Marker model singleton — avoids reloading ~1GB models on every call
_marker_models: dict | None = None


def _get_marker_models() -> dict:
    """Lazy-load and cache Marker models as a module-level singleton."""
    global _marker_models
    if _marker_models is None:
        from marker.models import create_model_dict

        logger.info("Loading Marker models (one-time)...")
        _marker_models = create_model_dict()
    return _marker_models


def _marker_pdf_to_markdown(file_path: str) -> str:
    """Convert PDF to Markdown using Marker.

    Marker is CPU/GPU intensive, so we run it in a thread.
    Models are cached as a singleton to avoid repeated loading.
    """
    try:
        from marker.converters.pdf import PdfConverter

        models = _get_marker_models()
        converter = PdfConverter(artifact_dict=models)
        rendered = converter(file_path)
        return rendered.markdown
    except ImportError:
        raise ImportError(
            "marker-pdf is required for PDF parsing. "
            "Install with: pip install marker-pdf"
        )


def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken (cl100k_base). Falls back to word-count estimate."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        # ~0.75 tokens per word estimate
        return max(1, int(len(text.split()) * 0.75))


def _has_headings_code_aware(markdown: str) -> bool:
    """Quick check if Markdown contains any headings outside code blocks.

    Stops at the first heading found — avoids scanning the entire document
    just to decide between heading-based vs paragraph-based tree building.
    """
    in_code_block = False

    for line in markdown.split("\n"):
        stripped = line.strip()
        if CODE_BLOCK_PATTERN.match(stripped):
            in_code_block = not in_code_block
            continue
        if not in_code_block and _heading_details(line):
            return True
    return False


def _heading_details(line: str) -> tuple[int, str] | None:
    """Return a normalized heading level/title for Markdown or pypdf text."""
    markdown_match = HEADING_PATTERN.match(line)
    if markdown_match:
        return len(markdown_match.group(1)), _sanitize_title(markdown_match.group(2))

    numbered_match = NUMBERED_HEADING_PATTERN.match(line)
    if not numbered_match:
        return None
    number = numbered_match.group("number")
    title = _sanitize_title(numbered_match.group("title"))
    # Do not turn lines like ``1 A`` into headings.  Numbered academic section
    # titles have enough alphabetic material to be meaningful retrieval labels.
    if sum(char.isalpha() for char in title) < 4:
        return None
    return min(6, len(number.split("."))), title


def _clip_to_token_budget(text: str, max_tokens: int, *, from_end: bool = False) -> str:
    """Trim text to an exact-ish token budget, using tiktoken when available."""
    if max_tokens <= 0:
        return ""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return text
        chosen = tokens[-max_tokens:] if from_end else tokens[:max_tokens]
        return enc.decode(chosen).strip()
    except ImportError:
        # CJK text can be space-free, so characters are the safer fallback.
        budget = max_tokens * 4
        return (text[-budget:] if from_end else text[:budget]).strip()


def _recursive_token_split(
    text: str,
    max_tokens: int = MAX_NODE_TOKENS,
    separators: tuple[str, ...] = ("\n\n", "\n", "。", ". ", "? ", "! ", "; ", "，", ", ", " "),
) -> list[str]:
    """Split a long text at semantic boundaries; never emit an oversized node."""
    text = text.strip()
    if not text:
        return []
    if _count_tokens(text) <= max_tokens:
        return [text]
    if not separators:
        chunks: list[str] = []
        remainder = text
        while remainder:
            chunk = _clip_to_token_budget(remainder, max_tokens)
            if not chunk:
                break
            chunks.append(chunk)
            remainder = remainder[len(chunk):].lstrip()
        return chunks

    separator = next((item for item in separators if item in text), None)
    if separator is None:
        return _recursive_token_split(text, max_tokens, ())

    pieces = text.split(separator)
    chunks: list[str] = []
    current = ""
    for index, piece in enumerate(pieces):
        piece = piece.strip()
        if not piece:
            continue
        suffix = separator if index < len(pieces) - 1 else ""
        candidate = f"{current}{separator if current else ''}{piece}{suffix}".strip()
        if _count_tokens(candidate) <= max_tokens:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        oversized_piece = f"{piece}{suffix}".strip()
        if _count_tokens(oversized_piece) > max_tokens:
            chunks.extend(_recursive_token_split(oversized_piece, max_tokens, separators[1:]))
        else:
            current = oversized_piece
    if current:
        chunks.append(current)
    return chunks or _recursive_token_split(text, max_tokens, separators[1:])


def _add_chunk_overlap(chunks: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    """Prefix later chunks with bounded tail context from their predecessor."""
    if len(chunks) < 2 or overlap_tokens <= 0:
        return chunks
    result = [chunks[0]]
    for previous, current in zip(chunks, chunks[1:]):
        # Tokenisation is not perfectly additive around a newline. Reserve a
        # few tokens and reduce overlap (never source content) if needed.
        overlap_budget = max(0, max_tokens - _count_tokens(current) - 4)
        overlap = _clip_to_token_budget(previous, min(overlap_tokens, overlap_budget), from_end=True)
        combined = f"{overlap}\n{current}".strip()
        # ``split_text_to_nodes`` reserves overlap space before splitting; this
        # guard is only defensive and must never silently drop source content.
        if _count_tokens(combined) > max_tokens:
            raise ValueError("recursive splitter exceeded its token budget")
        result.append(combined)
    return result


def split_text_to_nodes(
    text: str,
    max_tokens: int = MAX_NODE_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """Public, testable recursive splitter with a hard per-node token cap."""
    core_budget = max_tokens if overlap_tokens <= 0 else max(1, max_tokens - overlap_tokens)
    chunks = _recursive_token_split(text, core_budget)
    return _add_chunk_overlap(chunks, max_tokens, overlap_tokens)


def _split_into_paragraphs(text: str, max_tokens: int = MAX_NODE_TOKENS) -> list[dict]:
    """Split text without headings into paragraph-based nodes.

    Uses Deep-Research separator priority: \\n\\n > \\n > ". " > " "
    """
    # First split by double newlines (paragraph boundaries)
    paragraphs = text.split("\n\n")
    nodes = []
    current_chunk = []
    current_tokens = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        para_tokens = _count_tokens(para)

        # pypdf commonly emits an entire page or document as a single
        # paragraph.  Recurse before accumulating so this path cannot create a
        # 40k-character retrieval node.
        if para_tokens > max_tokens:
            if current_chunk:
                nodes.append({
                    "title": _sanitize_title(current_chunk[0][:80]),
                    "text": "\n\n".join(current_chunk),
                    "level": 1,
                })
                current_chunk = []
                current_tokens = 0
            for chunk in split_text_to_nodes(para, max_tokens=max_tokens):
                nodes.append({
                    "title": _sanitize_title(chunk[:80]),
                    "text": chunk,
                    "level": 1,
                })
            continue

        if current_tokens + para_tokens > max_tokens and current_chunk:
            nodes.append({
                "title": _sanitize_title(current_chunk[0][:80]),
                "text": "\n\n".join(current_chunk),
                "level": 1,
            })
            current_chunk = []
            current_tokens = 0

        current_chunk.append(para)
        current_tokens += para_tokens

    if current_chunk:
        nodes.append({
            "title": _sanitize_title(current_chunk[0][:80]),
            "text": "\n\n".join(current_chunk),
            "level": 1,
        })

    return nodes


def _markdown_to_tree(
    markdown: str,
    course_id: uuid.UUID,
    source_file: str,
) -> list[CourseContentTree]:
    """Convert Markdown to content tree nodes.

    Enhanced PageIndex pattern with:
    1. Quick heading check (early exit for no-heading documents)
    2. Single-pass code-block-aware tree building (no duplicate scan)
    3. No-heading fallback (paragraph splitting)
    4. Bottom-up token counting + tree thinning (merge small nodes)
    """
    if not markdown or not markdown.strip():
        return []

    lines = markdown.split("\n")

    # Step 1: Quick heading check (early exit, avoids full scan)
    if not _has_headings_code_aware(markdown):
        return _build_tree_from_paragraphs(markdown, course_id, source_file)

    # Step 2: Single-pass tree build from headings (code-block aware)
    nodes: list[CourseContentTree] = []
    stack: list[tuple[int, CourseContentTree]] = []
    order_counter: dict[str, int] = {}
    current_content_lines: list[str] = []

    def flush_content():
        if stack and current_content_lines:
            content = "\n".join(current_content_lines).strip()
            if content:
                stack[-1][1].content = content
        current_content_lines.clear()

    # Root node
    root = CourseContentTree(
        id=uuid.uuid4(),
        course_id=course_id,
        parent_id=None,
        title=source_file,
        level=0,
        order_index=0,
        source_file=source_file,
        source_type="pdf",
    )
    nodes.append(root)
    stack.append((0, root))

    in_code_block = False
    current_page_number: int | None = None

    for line in lines:
        stripped = line.strip()

        page_marker = PAGE_MARKER_PATTERN.match(line)
        if page_marker:
            # OCR output puts an explicit page marker before each generated
            # heading.  Flush before switching provenance so a node never
            # silently combines text from two pages.
            flush_content()
            current_page_number = int(page_marker.group("page"))
            continue

        # Track code blocks
        if CODE_BLOCK_PATTERN.match(stripped):
            in_code_block = not in_code_block
            current_content_lines.append(line)
            continue

        # Only parse headings outside code blocks
        if not in_code_block:
            heading = _heading_details(line)
            if heading:
                flush_content()

                level, title = heading

                while len(stack) > 1 and stack[-1][0] >= level:
                    stack.pop()

                parent = stack[-1][1]
                parent_key = str(parent.id)
                order_counter[parent_key] = order_counter.get(parent_key, 0) + 1

                node = CourseContentTree(
                    id=uuid.uuid4(),
                    course_id=course_id,
                    parent_id=parent.id,
                    title=title,
                    level=level,
                    order_index=order_counter[parent_key],
                    source_file=source_file,
                    source_type="pdf",
                    metadata_=_source_metadata(current_page_number),
                )
                nodes.append(node)
                stack.append((level, node))
                continue

        current_content_lines.append(line)

    flush_content()

    # Step 3: Remove useless root node
    # If root has no content and has children, it's just a structural wrapper.
    # If root has no content AND no children, drop it entirely.
    if len(nodes) > 1 and not nodes[0].content:
        # Root is empty — check if it has exactly one child (unwrap it)
        root_children = [n for n in nodes[1:] if n.parent_id == nodes[0].id]
        if len(root_children) == 1:
            # Promote the single child to root
            root_children[0].parent_id = None
            root_children[0].level = 0
            nodes = nodes[1:]
    elif len(nodes) == 1 and not nodes[0].content:
        # Single empty root — drop it
        return []

    # Step 4: Tree thinning — merge small nodes into parents
    nodes = _thin_tree(nodes)
    # Materialise table children before generic long-text splitting so an
    # oversized pipe table is chunked by rows (with repeated headers), rather
    # than cut at an arbitrary newline.
    nodes = _add_structured_content_nodes(nodes)
    return _enforce_content_chunk_limit(nodes)


def _build_tree_from_paragraphs(
    markdown: str,
    course_id: uuid.UUID,
    source_file: str,
) -> list[CourseContentTree]:
    """Build tree from paragraph splits when no headings are found."""
    para_nodes = _split_into_paragraphs(markdown)

    if not para_nodes:
        # Single root node with all content
        root = CourseContentTree(
            id=uuid.uuid4(),
            course_id=course_id,
            parent_id=None,
            title=source_file,
            level=0,
            order_index=0,
            content=markdown.strip(),
            source_file=source_file,
            source_type="pdf",
        )
        return [root]

    nodes: list[CourseContentTree] = []
    root = CourseContentTree(
        id=uuid.uuid4(),
        course_id=course_id,
        parent_id=None,
        title=source_file,
        level=0,
        order_index=0,
        source_file=source_file,
        source_type="pdf",
    )
    nodes.append(root)

    for i, pn in enumerate(para_nodes):
        node = CourseContentTree(
            id=uuid.uuid4(),
            course_id=course_id,
            parent_id=root.id,
            title=pn["title"],
            level=1,
            order_index=i + 1,
            content=pn["text"],
            source_file=source_file,
            source_type="pdf",
        )
        nodes.append(node)

    return _enforce_content_chunk_limit(_add_structured_content_nodes(nodes))


def _table_cells(line: str) -> list[str]:
    """Parse a simple Markdown table row while keeping the source text visible."""
    value = line.strip()
    if value.startswith("|"):
        value = value[1:]
    if value.endswith("|"):
        value = value[:-1]
    return [cell.strip().replace("\\|", "|") for cell in value.split("|")]


def _find_markdown_tables(markdown: str) -> list[dict]:
    """Find pipe tables and retain row/column data for RAG provenance."""
    lines = markdown.splitlines()
    tables: list[dict] = []
    index = 0
    while index + 1 < len(lines):
        if "|" not in lines[index] or not MARKDOWN_TABLE_SEPARATOR_PATTERN.match(lines[index + 1]):
            index += 1
            continue
        header = _table_cells(lines[index])
        separator = lines[index + 1].strip()
        cursor = index + 2
        rows: list[list[str]] = []
        while cursor < len(lines) and "|" in lines[cursor] and lines[cursor].strip():
            row = _table_cells(lines[cursor])
            if len(row) != len(header):
                break
            rows.append(row)
            cursor += 1
        if not header or not rows:
            index += 1
            continue
        caption = ""
        if index > 0:
            candidate = lines[index - 1].strip()
            if re.match(r"^(table|表)\s*\d*", candidate, re.IGNORECASE):
                caption = candidate
        tables.append({
            "caption": caption,
            "headers": header,
            "separator": separator,
            "rows": rows,
        })
        index = cursor
    return tables


def _render_table(headers: list[str], separator: str, rows: list[list[str]]) -> str:
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        separator,
        *["| " + " | ".join(row) + " |" for row in rows],
    ])


def _split_table_for_rag(table: dict) -> list[dict]:
    """Split oversized tables by rows, repeating headers in every RAG chunk."""
    headers = list(table["headers"])
    separator = str(table["separator"])
    rows = list(table["rows"])
    chunks: list[dict] = []
    current_rows: list[list[str]] = []
    row_start = 1
    for row_index, row in enumerate(rows, start=1):
        candidate_rows = [*current_rows, row]
        candidate = _render_table(headers, separator, candidate_rows)
        if not current_rows and _count_tokens(candidate) > MAX_NODE_TOKENS:
            # A single OCR table row can be extremely wide (for example a
            # free-text comment cell). It cannot remain a valid Markdown row
            # under the hard RAG budget, so preserve every labelled cell in
            # continuation fragments while keeping the original columns and
            # row number in metadata.
            labelled_row = "\n".join(
                f"{header}: {value}" for header, value in zip(headers, row)
            )
            prefix = (
                f"Table row {row_index} (continued)\n"
                f"Columns: {' | '.join(headers)}\n"
            )
            fragment_budget = max(1, MAX_NODE_TOKENS - _count_tokens(prefix) - 4)
            fragments = _recursive_token_split(labelled_row, fragment_budget)
            for fragment_index, fragment in enumerate(fragments, start=1):
                chunks.append({
                    "markdown": (
                        f"{prefix}Part {fragment_index}/{len(fragments)}\n{fragment}"
                    ),
                    "row_start": row_index,
                    "row_end": row_index,
                    "row_continuation": True,
                })
            row_start = row_index + 1
            continue
        if current_rows and _count_tokens(candidate) > MAX_NODE_TOKENS:
            chunks.append({
                "markdown": _render_table(headers, separator, current_rows),
                "row_start": row_start,
                "row_end": row_index - 1,
            })
            current_rows = [row]
            row_start = row_index
        else:
            current_rows = candidate_rows
    if current_rows:
        chunks.append({
            "markdown": _render_table(headers, separator, current_rows),
            "row_start": row_start,
            "row_end": len(rows),
        })
    return chunks


def _node_page_number(node: CourseContentTree) -> int | None:
    source = (node.metadata_ or {}).get("source", {})
    value = source.get("page_number") if isinstance(source, dict) else None
    return int(value) if isinstance(value, int) or (isinstance(value, str) and value.isdigit()) else None


def _normalise_sibling_order(nodes: list[CourseContentTree]) -> list[CourseContentTree]:
    by_parent: dict[uuid.UUID | None, list[CourseContentTree]] = {}
    for node in nodes:
        by_parent.setdefault(node.parent_id, []).append(node)
    for siblings in by_parent.values():
        siblings.sort(key=lambda item: (item.order_index, str(item.id)))
        for index, node in enumerate(siblings):
            node.order_index = index
    return nodes


def _add_structured_content_nodes(nodes: list[CourseContentTree]) -> list[CourseContentTree]:
    """Add table, figure, formula and provider-chart children without losing prose.

    Markdown remains on its parent node for readable teaching context.  The
    children are compact, typed retrieval units with table cells/row ranges and
    page provenance so a query about a caption or a single cell has an exact
    target instead of relying on flattened paragraph text.
    """
    expanded = list(nodes)
    for node in list(nodes):
        content = (node.content or "").strip()
        if not content:
            continue
        metadata = dict(node.metadata_ or {})
        page_number = _node_page_number(node)
        structures: list[dict] = []
        child_order = 1_000_000

        for table_index, table in enumerate(_find_markdown_tables(content), start=1):
            chunks = _split_table_for_rag(table)
            structures.append({
                "type": "table",
                "caption": table["caption"],
                "columns": table["headers"],
                "row_count": len(table["rows"]),
                "chunks": len(chunks),
            })
            for chunk_index, chunk in enumerate(chunks, start=1):
                title = table["caption"] or f"Table {table_index}"
                if len(chunks) > 1:
                    title = f"{title} (rows {chunk['row_start']}-{chunk['row_end']})"
                table_metadata = {
                    "content_type": "table",
                    "source": {"page_number": page_number} if page_number is not None else {},
                    "table": {
                        "caption": table["caption"],
                        "columns": table["headers"],
                        "row_start": chunk["row_start"],
                        "row_end": chunk["row_end"],
                        "row_count": len(table["rows"]),
                        "chunk_index": chunk_index,
                        "chunk_total": len(chunks),
                        "row_continuation": bool(chunk.get("row_continuation")),
                    },
                }
                expanded.append(CourseContentTree(
                    id=uuid.uuid4(),
                    course_id=node.course_id,
                    parent_id=node.id,
                    title=_sanitize_title(title),
                    content=chunk["markdown"],
                    level=min(node.level + 1, 6),
                    order_index=child_order,
                    source_file=node.source_file,
                    source_type=node.source_type,
                    content_category=node.content_category,
                    metadata_=table_metadata,
                ))
                child_order += 1

        figures = MARKDOWN_IMAGE_PATTERN.findall(content)
        for figure_index, (alt_text, asset_reference) in enumerate(figures, start=1):
            title = _sanitize_title(alt_text or f"Figure {figure_index}")
            structures.append({"type": "figure", "caption": alt_text, "asset_reference": asset_reference})
            expanded.append(CourseContentTree(
                id=uuid.uuid4(),
                course_id=node.course_id,
                parent_id=node.id,
                title=title,
                content=f"Figure evidence: {alt_text or title}\nAsset reference: {asset_reference}",
                level=min(node.level + 1, 6),
                order_index=child_order,
                source_file=node.source_file,
                source_type=node.source_type,
                content_category=node.content_category,
                metadata_={
                    "content_type": "figure",
                    "source": {"page_number": page_number} if page_number is not None else {},
                    "figure": {"caption": alt_text, "asset_reference": asset_reference},
                },
            ))
            child_order += 1

        for formula_index, formula in enumerate(DISPLAY_FORMULA_PATTERN.findall(content), start=1):
            cleaned = formula.strip()
            if not cleaned:
                continue
            structures.append({"type": "formula", "index": formula_index})
            expanded.append(CourseContentTree(
                id=uuid.uuid4(),
                course_id=node.course_id,
                parent_id=node.id,
                title=f"Formula {formula_index}",
                content=f"$$\n{cleaned}\n$$",
                level=min(node.level + 1, 6),
                order_index=child_order,
                source_file=node.source_file,
                source_type=node.source_type,
                content_category=node.content_category,
                metadata_={
                    "content_type": "formula",
                    "source": {"page_number": page_number} if page_number is not None else {},
                },
            ))
            child_order += 1

        for evidence_index, raw_line in enumerate(content.splitlines(), start=1):
            match = OCR_VISUAL_EVIDENCE_PATTERN.match(raw_line)
            if not match:
                continue
            kind, evidence = match.groups()
            kind = kind.lower()
            structures.append({"type": kind, "evidence": evidence})
            expanded.append(CourseContentTree(
                id=uuid.uuid4(),
                course_id=node.course_id,
                parent_id=node.id,
                title=f"OCR {kind} evidence {evidence_index}",
                content=evidence.strip(),
                level=min(node.level + 1, 6),
                order_index=child_order,
                source_file=node.source_file,
                source_type=node.source_type,
                content_category=node.content_category,
                metadata_={
                    "content_type": kind,
                    "source": {"page_number": page_number} if page_number is not None else {},
                    "ocr_provider_evidence": True,
                },
            ))
            child_order += 1

        if structures:
            metadata["structured_blocks"] = structures
            node.metadata_ = metadata
    return _normalise_sibling_order(expanded)


def _enforce_content_chunk_limit(nodes: list[CourseContentTree]) -> list[CourseContentTree]:
    """Replace every oversized node with ordered sibling chunks.

    The tree keeps its original source/parent provenance.  ``metadata.chunk``
    makes it visible to the evaluator and UI that a section was mechanically
    split, while overlap preserves enough local context for retrieval.
    """
    expanded: list[CourseContentTree] = []
    for node in nodes:
        content = (node.content or "").strip()
        if not content or _count_tokens(content) <= MAX_NODE_TOKENS:
            expanded.append(node)
            continue
        chunks = split_text_to_nodes(content)
        total = len(chunks)
        base_order = node.order_index
        for index, chunk in enumerate(chunks, start=1):
            metadata = dict(node.metadata_ or {})
            metadata["chunk"] = {
                "index": index,
                "total": total,
                "token_count": _count_tokens(chunk),
                "overlap_tokens": CHUNK_OVERLAP_TOKENS if index > 1 else 0,
            }
            if index == 1:
                node.content = chunk
                node.metadata_ = metadata
                node.order_index = base_order * 1000
                expanded.append(node)
                continue
            expanded.append(CourseContentTree(
                id=uuid.uuid4(),
                course_id=node.course_id,
                parent_id=node.parent_id,
                title=f"{node.title} (part {index}/{total})"[:500],
                content=chunk,
                level=node.level,
                order_index=(base_order * 1000) + index,
                source_file=node.source_file,
                source_type=node.source_type,
                content_category=node.content_category,
                metadata_=metadata,
            ))

    # Splitting produces sibling nodes; make their order deterministic without
    # relying on fractional order indexes (the DB column is an integer).
    return _normalise_sibling_order(expanded)


def _thin_tree(nodes: list[CourseContentTree]) -> list[CourseContentTree]:
    """Merge small child nodes into their parent.

    Ported from PageIndex tree_thinning_for_index() (page_index_md.py L135-187).
    Nodes whose subtree has fewer than MIN_NODE_TOKENS get merged upward.
    """
    if len(nodes) <= 2:
        return nodes

    # Build parent→children map
    children_map: dict[str, list[int]] = {}
    for i, node in enumerate(nodes):
        nid = str(node.id)
        pid = str(node.parent_id) if node.parent_id else None
        if pid:
            children_map.setdefault(pid, []).append(i)

    def collect_subtree_indices(root_index: int) -> list[int]:
        """Collect node indices for a subtree in source order."""
        nid = str(nodes[root_index].id)
        result = [root_index]
        for child_index in sorted(children_map.get(nid, [])):
            result.extend(collect_subtree_indices(child_index))
        return result

    # Bottom-up token counting
    token_counts = [0] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        own_text = nodes[i].content or ""
        own_tokens = _count_tokens(own_text) if own_text else 0
        child_tokens = sum(token_counts[ci] for ci in children_map.get(str(nodes[i].id), []))
        token_counts[i] = own_tokens + child_tokens

    # Identify nodes to merge (skip root at index 0)
    indices_to_remove = set()
    for i in range(len(nodes) - 1, 0, -1):
        if i in indices_to_remove:
            continue

        nid = str(nodes[i].id)
        children_indices = children_map.get(nid, [])

        if token_counts[i] < MIN_NODE_TOKENS and children_indices:
            # Merge children content into this node
            merged_parts = []
            if nodes[i].content:
                merged_parts.append(nodes[i].content)

            for ci in sorted(children_indices):
                for subtree_index in collect_subtree_indices(ci):
                    if subtree_index not in indices_to_remove and nodes[subtree_index].content:
                        merged_parts.append(nodes[subtree_index].content)
                    indices_to_remove.add(subtree_index)

            if merged_parts:
                nodes[i].content = "\n\n".join(merged_parts)

    # Remove merged nodes
    result = [n for i, n in enumerate(nodes) if i not in indices_to_remove]
    return result


async def parse_pdf_to_tree(
    file_path: str,
    course_id: uuid.UUID,
    source_file: str,
) -> list[CourseContentTree]:
    """Full pipeline: PDF → Marker → Markdown → content tree nodes."""
    loop = asyncio.get_event_loop()

    # Run Marker in a thread (it's CPU-intensive)
    markdown = await loop.run_in_executor(
        None, partial(_marker_pdf_to_markdown, file_path)
    )

    # Build content tree
    nodes = _markdown_to_tree(markdown, course_id, source_file)
    return nodes
