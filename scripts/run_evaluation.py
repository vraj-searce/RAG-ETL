#!/usr/bin/env python3
"""
Run the three evaluation queries and save traces.

Test 1: Verification - total jobs + citation
Test 2: Data Synthesis - Pure-Play South-West vs National
Test 3: CAGR - 2022 baseline to 2030 target
"""

import json
import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, HumanMessage

from backend.agent.graph import get_agent

TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"

TEST_QUERIES = [
    {
        "id": "test_1",
        "query": "What is the total number of jobs reported, and where exactly is this stated?",
        "expected": {"jobs": 7351, "page_ref": True},
    },
    {
        "id": "test_2",
        "query": "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average.",
        "expected": {"south_west_higher": True, "cork_pct": "~28.7", "national_pct": "~26.0"},
    },
    {
        "id": "test_3",
        "query": "Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?",
        "expected": {"cagr_pct": "~10.2", "baseline": 7351, "target": 17000},
    },
]


def _serialize_message(msg) -> dict:
    """Convert a message to a JSON-serializable dict."""
    out = {"type": type(msg).__name__}
    if hasattr(msg, "content"):
        out["content"] = (
            msg.content if isinstance(msg.content, str) else str(msg.content)[:500]
        )
    if hasattr(msg, "name"):
        out["name"] = msg.name
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        out["tool_calls"] = [
            {"name": tc.get("name"), "args": tc.get("args", {})}
            for tc in msg.tool_calls
        ]
    return out


def run_evaluation():
    """Run all three test queries and save traces."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    agent = get_agent()

    for test in TEST_QUERIES:
        print(f"\n{'='*60}")
        print(f"Query: {test['query'][:80]}...")
        print("=" * 60)

        result = agent.invoke({"messages": [HumanMessage(content=test["query"])]})
        messages = result.get("messages", [])

        # Extract final answer
        answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content and isinstance(msg.content, str):
                answer = msg.content.strip()
                break

        trace = {
            "test_id": test["id"],
            "query": test["query"],
            "expected": test["expected"],
            "answer": answer,
            "steps": [_serialize_message(m) for m in messages],
            "num_steps": len(messages),
        }

        # Save trace
        trace_path = TRACES_DIR / f"{test['id']}.json"
        with open(trace_path, "w") as f:
            json.dump(trace, f, indent=2)
        print(f"Trace saved: {trace_path}")

        print(f"\nAnswer:\n{answer[:500]}{'...' if len(answer) > 500 else ''}")

    print("\nDone. Check traces/ for full execution logs.")


if __name__ == "__main__":
    run_evaluation()
