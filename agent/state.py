"""
Agent state definition for the LangGraph RCA agent.

Extends LangGraph's MessagesState with manufacturing-domain context fields
so that every graph node can access accumulated evidence and the audit trail
without parsing message history.
"""

from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # Core LangGraph message list (append-only via add_messages reducer)
    messages: Annotated[list, add_messages]

    # Accumulated tool outputs stored for RCA synthesis
    sql_results: str
    anomaly_results: str
    vector_results: str

    # Audit / lineage
    session_id: str
    step_count: int
