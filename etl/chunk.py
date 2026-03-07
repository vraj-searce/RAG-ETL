"""Chunking strategy: narrative chunks and table chunks with metadata."""

from dataclasses import dataclass, field
from typing import Any

import tiktoken

from etl.extract import ExtractionResult, ExtractedPage


@dataclass
class Chunk:
    """A chunk of content with metadata for retrieval."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _count_tokens(text: str, model: str = "cl100k_base") -> int:
    """Count tokens for chunk sizing."""
    try:
        enc = tiktoken.get_encoding(model)
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4  # rough fallback


def chunk_narrative(
    pages: list[ExtractedPage],
    target_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[Chunk]:
    """Create semantic chunks from narrative text with overlap."""
    chunks: list[Chunk] = []
    chunk_idx = 0

    for page in pages:
        if not page.text.strip():
            continue

        tokens = _count_tokens(page.text)
        if tokens <= target_tokens:
            chunks.append(
                Chunk(
                    chunk_id=f"narr_{chunk_idx}",
                    text=page.text,
                    metadata={
                        "page_start": page.page_num,
                        "page_end": page.page_num,
                        "chunk_type": "narrative",
                        "source": "pdf",
                    },
                )
            )
            chunk_idx += 1
        else:
            # Simple split by sentences/paragraphs to avoid mid-word cuts
            parts = page.text.split("\n\n")
            current = ""
            current_tokens = 0
            start_page = page.page_num

            for i, part in enumerate(parts):
                part_tokens = _count_tokens(part)
                if current_tokens + part_tokens > target_tokens and current:
                    chunks.append(
                        Chunk(
                            chunk_id=f"narr_{chunk_idx}",
                            text=current.strip(),
                            metadata={
                                "page_start": start_page,
                                "page_end": page.page_num,
                                "chunk_type": "narrative",
                                "source": "pdf",
                            },
                        )
                    )
                    chunk_idx += 1
                    current = part + "\n\n"
                    current_tokens = part_tokens
                    start_page = page.page_num
                else:
                    current += (part + "\n\n") if part else ""
                    current_tokens += part_tokens

            if current.strip():
                chunks.append(
                    Chunk(
                        chunk_id=f"narr_{chunk_idx}",
                        text=current.strip(),
                        metadata={
                            "page_start": start_page,
                            "page_end": page.page_num,
                            "chunk_type": "narrative",
                            "source": "pdf",
                        },
                    )
                )
                chunk_idx += 1

    return chunks


def chunk_tables(all_tables: list[dict[str, Any]]) -> list[Chunk]:
    """Create one chunk per table with full tabular data as markdown."""
    chunks: list[Chunk] = []
    for i, tbl in enumerate(all_tables):
        page = tbl.get("page", 0)
        raw = tbl.get("raw", tbl.get("data", []))
        if isinstance(raw, list) and raw:
            # Convert to markdown table
            rows = raw if isinstance(raw[0], (list, tuple)) else [raw]
            header = rows[0] if rows else []
            body = rows[1:] if len(rows) > 1 else []
            lines = ["| " + " | ".join(str(c) for c in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
            for row in body:
                lines.append("| " + " | ".join(str(c) for c in row) + " |")
            text = "\n".join(lines)
        else:
            import json
            text = json.dumps(tbl.get("data", tbl), indent=2)

        chunks.append(
            Chunk(
                chunk_id=f"table_{i}",
                text=text,
                metadata={
                    "page": page,
                    "table_id": f"p{page}_t{i}",
                    "chunk_type": "table",
                    "source": "pdf",
                },
            )
        )
    return chunks


def chunk(extraction: ExtractionResult) -> list[Chunk]:
    """
    Chunk extraction result into narrative and table chunks.
    Returns list of Chunk with metadata for ChromaDB and SQLite.
    """
    narrative_chunks = chunk_narrative(extraction.pages)
    table_chunks = chunk_tables(extraction.all_tables)
    return narrative_chunks + table_chunks
