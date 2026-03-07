"""PDF extraction: narrative text and tables."""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

import pdfplumber
import pandas as pd


@dataclass
class ExtractedPage:
    """Text and tables extracted from a single PDF page."""

    page_num: int
    text: str
    tables: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Full extraction result from a PDF."""

    pages: list[ExtractedPage] = field(default_factory=list)
    all_tables: list[dict[str, Any]] = field(default_factory=list)


def extract_text_with_pdfplumber(pdf_path: Path) -> list[ExtractedPage]:
    """Extract narrative text and page boundaries using pdfplumber."""
    pages: list[ExtractedPage] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables_raw = page.extract_tables()
            tables = []
            for t in tables_raw or []:
                if t and any(cell for row in t for cell in row if cell):
                    headers = t[0] if t else None
                    # Deduplicate column names to avoid DataFrame warning
                    if headers:
                        seen: dict[str, int] = {}
                        new_headers = []
                        for h in headers:
                            h_str = str(h) if h else ""
                            seen[h_str] = seen.get(h_str, 0) + 1
                            new_headers.append(h_str if seen[h_str] == 1 else f"{h_str}_{seen[h_str]}")
                        df = pd.DataFrame(t[1:], columns=new_headers)
                    else:
                        df = pd.DataFrame(t[1:])
                    tables.append({"page": i, "data": df.to_dict(orient="records"), "raw": t})
            pages.append(ExtractedPage(page_num=i, text=text.strip(), tables=tables))
    return pages


def extract_tables_with_camelot(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract tables using camelot (stream mode for whitespace-separated)."""
    try:
        import camelot
    except ImportError:
        return []

    tables: list[dict[str, Any]] = []
    try:
        # Stream mode works for tables without clear borders
        stream_tables = camelot.read_pdf(str(pdf_path), pages="all", flavor="stream")
        for t in stream_tables:
            if t.df is not None and not t.df.empty:
                tables.append({
                    "page": t.page,
                    "data": t.df.to_dict(orient="records"),
                    "raw": t.df.values.tolist(),
                })
    except Exception:
        pass
    return tables


def extract(pdf_path: str | Path) -> ExtractionResult:
    """
    Extract text and tables from a PDF.
    Uses pdfplumber for text + page-aware table extraction.
    Falls back to camelot for additional table extraction if available.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages = extract_text_with_pdfplumber(path)
    camelot_tables = extract_tables_with_camelot(path)

    all_tables: list[dict[str, Any]] = []
    for p in pages:
        for t in p.tables:
            all_tables.append(t)
    for t in camelot_tables:
        if t not in all_tables:
            all_tables.append(t)

    return ExtractionResult(pages=pages, all_tables=all_tables)
