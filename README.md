# Cyber Ireland 2022: Agentic RAG System

An autonomous intelligence system that transforms the Cyber Ireland 2022 Report into queryable knowledge.

## Requirements

- **Python 3.12** (ChromaDB is incompatible with Python 3.13+)
- Install via [python.org](https://www.python.org/downloads/) or `brew install python@3.12`

## Setup

1. Create virtual environment with Python 3.12 and install dependencies:
   ```bash
   python3.12 -m venv venv
   source venv/bin/activate  # or `venv\Scripts\activate` on Windows
   pip install -r requirements.txt
   ```

2. Place the PDF in `data/`:
   - Download: [State of the Cyber Security Sector in Ireland 2022](https://cyberireland.ie/wp-content/uploads/2022/05/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf)
   - Save as: `data/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf`

3. Run ETL pipeline:
   ```bash
   python -m etl.run_pipeline
   ```

4. Start the backend:
   ```bash
   uvicorn backend.main:app --reload
   ```

5. Query:
   ```bash
   curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"query": "What is the total number of jobs reported?"}'
   ```

## Project Structure

```
├── data/           # PDF source (place report here)
├── etl/             # ETL pipeline (extract, chunk, load)
├── backend/         # FastAPI + LangGraph agent
├── scripts/         # Evaluation script
├── traces/          # Execution logs for test queries
└── requirements.txt
```
