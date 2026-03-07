"""Configuration for the agentic backend."""

from pathlib import Path

# Project root (parent of backend/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"
SQLITE_PATH = PROJECT_ROOT / "data" / "cyber_ireland.db"
COLLECTION_NAME = "cyber_ireland_2022"

# Retrieval defaults
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
