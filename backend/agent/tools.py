"""
Agent tools for the Cyber Ireland 2022 RAG system.

Each tool has a clear description so the LLM knows when and how to use it.
"""

import re
import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from backend.config import CHROMA_PATH, COLLECTION_NAME, DEFAULT_TOP_K, MAX_TOP_K, SQLITE_PATH

# ---------------------------------------------------------------------------
# ChromaDB client (lazy init)
# ---------------------------------------------------------------------------

_CHROMA_CLIENT = None
_EMBEDDINGS = None


def _get_chroma_client():
    """Lazy-load ChromaDB client."""
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        import chromadb
        from chromadb.config import Settings
        _CHROMA_CLIENT = chromadb.PersistentClient(
            path=str(CHROMA_PATH),
            settings=Settings(anonymized_telemetry=False),
        )
    return _CHROMA_CLIENT


def _get_embeddings():
    """Lazy-load OpenAI embeddings for semantic search."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=True)
        from langchain_openai import OpenAIEmbeddings
        _EMBEDDINGS = OpenAIEmbeddings(model="text-embedding-3-small")
    return _EMBEDDINGS


# ---------------------------------------------------------------------------
# Tool 1: search_document
# ---------------------------------------------------------------------------

@tool
def search_document(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """
    Search the Cyber Ireland 2022 Report by meaning (semantic search).

    USE THIS WHEN: The user asks about facts, figures, or concepts in the report
    (e.g. "total jobs", "Pure-Play firms", "2030 target", "where is X stated").

    Args:
        query: Natural language search (e.g. "total number of cyber security jobs")
        top_k: Number of chunks to return (default 5, max 20)

    Returns:
        Text of the most relevant chunks with page numbers. Use this to answer
        factual questions and to find citations (page numbers).
    """
    top_k = min(max(1, top_k), MAX_TOP_K)
    try:
        client = _get_chroma_client()
        collection = client.get_collection(COLLECTION_NAME)
        embeddings_fn = _get_embeddings()
        query_embedding = embeddings_fn.embed_query(query)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas"],
        )
    except Exception as e:
        return f"[Error] search_document failed: {e}"

    if not results["documents"] or not results["documents"][0]:
        return "[No results] No matching chunks found."

    parts = []
    for i, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0] or []), 1):
        page = meta.get("page") or meta.get("page_start") or meta.get("page_end") or "?"
        parts.append(f"[Chunk {i}] (Page {page})\n{doc}")
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Tool 2: query_structured_data
# ---------------------------------------------------------------------------

SQLITE_SCHEMA = """
Tables and columns (use these in your SQL):

- employment_targets: report_year, baseline_jobs, target_jobs, target_year, source_page, source_section
- regional_offices: region, dedicated_offices, diversified_offices, total_offices, businesses_per_10k, source_page
- sector_summary: total_firms, total_employment, dedicated_firms, dedicated_pct, diversified_firms, diversified_pct, source_page

Regions in regional_offices: Cork (South-West), Galway, Dublin, Limerick, Belfast, Ireland (national).
"""


@tool
def query_structured_data(sql_query: str) -> str:
    """
    Run a SQL query on the report's structured tables (employment, regional data, sector summary).

    USE THIS WHEN: The user asks for exact numbers, comparisons, or table data
    (e.g. "baseline jobs", "2030 target", "Pure-Play concentration South-West vs National",
    "Cork dedicated offices", "employment by region").

    Args:
        sql_query: A valid SQLite SELECT query. Tables: employment_targets, regional_offices, sector_summary.

    Returns:
        Query results as rows. Use these numbers for comparisons and calculations.
    """
    # Safety: only allow SELECT
    sql_upper = sql_query.strip().upper()
    if not sql_upper.startswith("SELECT"):
        return "[Error] Only SELECT queries are allowed."
    if any(x in sql_upper for x in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE")):
        return "[Error] Only SELECT queries are allowed."

    try:
        conn = sqlite3.connect(SQLITE_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.execute(sql_query)
        rows = cur.fetchall()
        conn.close()
    except sqlite3.Error as e:
        return f"[Error] SQL failed: {e}"

    if not rows:
        return "[Empty] No rows returned."

    # Format as readable table
    keys = list(rows[0].keys())
    lines = [" | ".join(keys)]
    lines.append("-" * (sum(len(str(k)) for k in keys) + 3 * (len(keys) - 1)))
    for row in rows:
        lines.append(" | ".join(str(row[k]) for k in keys))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 3: calculate
# ---------------------------------------------------------------------------

# Allowed: numbers, + - * / ** ( ), parentheses, decimal point
_SAFE_EXPR_RE = re.compile(r"^[\d\s+\-*/().]+$")


@tool
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression. Use this for CAGR, percentages, and arithmetic.

    USE THIS WHEN: The user asks for a calculation (e.g. "CAGR to reach 17000 from 7351 over 8 years",
    "percentage of Pure-Play in Cork", "growth rate").

    Args:
        expression: Math expression using + - * / ** ( ). Examples:
          - CAGR: (17000/7351)**(1/8)-1
          - Percentage: 37/129*100
          - Simple: 17000-7351

    Returns:
        The numeric result. Round to 2 decimal places for percentages.
    """
    expr = expression.strip().replace(",", "")
    if not _SAFE_EXPR_RE.match(expr):
        return "[Error] Only numbers and + - * / ** ( ) allowed. No letters or other symbols."

    try:
        result = eval(expr)
        if isinstance(result, float):
            return f"{result:.4f}"
        return str(result)
    except Exception as e:
        return f"[Error] Calculation failed: {e}"


# ---------------------------------------------------------------------------
# Tool 4: get_page_context
# ---------------------------------------------------------------------------

@tool
def get_page_context(page_number: int) -> str:
    """
    Get all content from a specific page of the report. Use for verification and citations.

    USE THIS WHEN: The user asks "where is this stated?" or "what page?" or you need
    to verify a fact with exact page context.

    Args:
        page_number: Page number (1-39 for this report)

    Returns:
        All chunks that contain content from that page, with their text.
    """
    page_num = int(page_number)
    if page_num < 1 or page_num > 50:
        return "[Error] Page number should be between 1 and 50."

    try:
        client = _get_chroma_client()
        collection = client.get_collection(COLLECTION_NAME)

        # Get chunks where: page == N, or (page_start <= N <= page_end)
        # ChromaDB where: $or of conditions
        results = collection.get(
            where={
                "$or": [
                    {"page": page_num},
                    {
                        "$and": [
                            {"page_start": {"$lte": page_num}},
                            {"page_end": {"$gte": page_num}},
                        ]
                    },
                ]
            },
            include=["documents", "metadatas"],
        )
    except Exception as e:
        return f"[Error] get_page_context failed: {e}"

    if not results["documents"]:
        return f"[Empty] No content found for page {page_num}."

    parts = []
    for doc, meta in zip(results["documents"], results["metadatas"] or []):
        page = meta.get("page") or meta.get("page_start") or "?"
        parts.append(f"(Page {page})\n{doc}")
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Tool list for the agent
# ---------------------------------------------------------------------------

def get_tools() -> list:
    """Return all tools for the LangGraph agent."""
    return [
        search_document,
        query_structured_data,
        calculate,
        get_page_context,
    ]


def get_schema_hint() -> str:
    """Return schema info for the system prompt (helps LLM use query_structured_data)."""
    return SQLITE_SCHEMA
