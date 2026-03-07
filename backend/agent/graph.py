"""
LangGraph agent for the Cyber Ireland 2022 RAG system.

Uses create_react_agent: LLM -> tools -> LLM loop until done.
"""

from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from backend.agent.tools import get_schema_hint, get_tools

# Load .env before creating LLM
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=True)

SYSTEM_PROMPT = """You are an expert assistant for the "State of the Cyber Security Sector in Ireland 2022" report.

Your job is to answer user questions accurately using the report's content. You have access to tools:

1. search_document - Semantic search. Use for facts, concepts, "where is X stated", citations.
2. query_structured_data - SQL on tables. Use for exact numbers, comparisons (e.g. Pure-Play South-West vs National).
3. calculate - Math (CAGR, percentages). Use when you need to compute; never do math yourself.
4. get_page_context - Get full page content. Use for verification and "what page?" questions.

Always cite page numbers when possible. For comparisons, use query_structured_data then calculate if needed.
For CAGR: formula is (target/start)**(1/years)-1.

Structured data schema (for query_structured_data):
""" + get_schema_hint()


def create_agent():
    """Create and return the compiled LangGraph agent."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = get_tools()

    graph = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
    )
    return graph


# Singleton for reuse
_agent = None


def get_agent():
    """Get or create the agent (lazy init)."""
    global _agent
    if _agent is None:
        _agent = create_agent()
    return _agent
