"""FastAPI app with /query endpoint."""

import re
import sys
from pathlib import Path

# Ensure project root is on path when running uvicorn
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.agent.graph import get_agent
from backend.config import SQLITE_PATH
from etl.load import load_sqlite


app = FastAPI(
    title="Cyber Ireland 2022 RAG API",
    description="Query the State of the Cyber Security Sector in Ireland 2022 report",
)


@app.on_event("startup")
def startup():
    """Ensure SQLite is initialized with curated data on startup."""
    load_sqlite(SQLITE_PATH)


class QueryRequest(BaseModel):
    """Request body for /query."""

    query: str


class QueryResponse(BaseModel):
    """Response from /query."""

    answer: str
    citations: list[str] = []
    trace_id: str | None = None


@app.get("/health")
def health():
    """Health check."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """
    Process a natural language query against the Cyber Ireland 2022 report.

    The agent uses tools (search, SQL, calculate) to retrieve and synthesize an answer.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        agent = get_agent()
        from langchain_core.messages import HumanMessage

        result = agent.invoke(
            {"messages": [HumanMessage(content=request.query.strip())]}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Extract final answer from last AIMessage
    messages = result.get("messages", [])
    answer = ""
    citations = []

    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content and isinstance(msg.content, str):
            answer = msg.content.strip()
            break

    # Extract page numbers from tool messages as citations
    for msg in messages:
        if hasattr(msg, "name") and hasattr(msg, "content"):
            if "page" in str(msg.content).lower() or "Page" in str(msg.content):
                # Simple heuristic: look for "Page N" patterns
                for m in re.finditer(r"[Pp]age\s*(\d+)", str(msg.content)):
                    pg = m.group(1)
                    if pg not in citations:
                        citations.append(pg)

    return QueryResponse(
        answer=answer or "[No answer generated]",
        citations=sorted(set(citations))[:10],
    )
