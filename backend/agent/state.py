"""Agent state definition for the Cyber Ireland RAG agent."""

from typing import Annotated, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """
    State for the LangGraph agent.

    - messages: Conversation history (user, assistant, tool messages).
      Uses add_messages reducer to append new messages.
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
