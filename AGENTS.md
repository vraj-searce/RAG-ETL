# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This is a Python 3.12 **Agentic RAG** system for querying the "State of the Cyber Security Sector in Ireland 2022" report. It consists of:

- **ETL pipeline** (`etl/`) — extracts text/tables from a PDF, chunks them, loads into ChromaDB + SQLite
- **FastAPI backend** (`backend/`) — serves a `/query` endpoint using a LangGraph ReAct agent with OpenAI GPT-4o-mini
- **Evaluation scripts** (`scripts/`) — runs test queries and saves traces

### Running the application

All commands assume the virtualenv is activated: `source venv/bin/activate`

- **Start backend**: `uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000`
- **Health check**: `curl http://localhost:8000/health`
- **Query**: `curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"query": "your question"}'`

### Key caveats

- **Python 3.12 required** — ChromaDB is incompatible with Python 3.13+.
- **OPENAI_API_KEY** must be set as an environment variable (or in a `.env` file at the project root). It is used for LLM inference (GPT-4o-mini) and embeddings (text-embedding-3-small).
- The PDF report must be downloaded to `data/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf` before running the ETL. The ETL populates `data/chroma_db/` (ChromaDB) and `data/cyber_ireland.db` (SQLite).
- SQLite tables are auto-seeded on backend startup from curated data (no ETL needed for SQL-tool queries), but ChromaDB requires the full ETL to have been run for semantic search to work.
- **Lint**: `ruff check .` — existing codebase has some pre-existing E402/F401 warnings.
- No automated test suite (pytest etc.) exists; the evaluation script (`python scripts/run_evaluation.py`) runs 3 test queries against the agent.
- `ghostscript` system package is needed for `camelot-py` table extraction in the ETL.
