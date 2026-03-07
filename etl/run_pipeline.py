"""Run the full ETL pipeline."""

import sys
from pathlib import Path

# Add project root for imports
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Load .env before any code that needs OPENAI_API_KEY
from dotenv import load_dotenv
load_dotenv(project_root / ".env")

from etl.extract import extract
from etl.chunk import chunk
from etl.load import load


def run_pipeline(pdf_path: str | Path | None = None) -> None:
    """
    Run ETL: extract -> chunk -> load.

    PDF path defaults to data/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf
    """
    project_root = Path(__file__).resolve().parent.parent
    default_pdf = project_root / "data" / "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"

    path = Path(pdf_path) if pdf_path else default_pdf
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}. Place the report in data/ and run again.")

    print("Extracting from PDF...")
    extraction = extract(path)
    print(f"  Pages: {len(extraction.pages)}, Tables: {len(extraction.all_tables)}")

    print("Chunking...")
    chunks = chunk(extraction)
    print(f"  Chunks: {len(chunks)}")

    print("Loading to ChromaDB and SQLite...")
    chroma_dir = project_root / "data" / "chroma_db"
    sqlite_path = project_root / "data" / "cyber_ireland.db"
    load(chunks, chroma_dir=chroma_dir, sqlite_path=sqlite_path)

    print("Done. ChromaDB:", chroma_dir, "| SQLite:", sqlite_path)


if __name__ == "__main__":
    run_pipeline()
