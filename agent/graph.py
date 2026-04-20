"""
LangGraph Agent Graph — Multi-Step Reasoning for Root Cause Analysis.

Architecture:
  START
    │
    ▼
  agent  ←─────────────────────────────────────────────┐
    │                                                   │
    ├── (tools_condition) -> has tool calls -> tools ────┘
    │
    └── (no tool calls) -> END

The `agent` node uses Claude 3.5 Sonnet with bound tools.  Claude reasons about
which tool to call next (ReAct pattern), the `tools` node executes the call, and
control returns to `agent` until Claude issues a final answer.

Each tool call and reasoning step is logged to the SQLite audit database via
AgentAuditLogger to satisfy regulated-environment traceability requirements.
"""

import time
import uuid
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.prompts import AGENT_SYSTEM_PROMPT
from agent.state import AgentState
from agent.tools.anomaly_tool import detect_anomalies
from agent.tools.rca_tool import perform_rca_analysis
from agent.tools.sql_tool import query_delta_lake
from agent.tools.vector_search_tool import search_maintenance_docs
from audit.lineage_logger import AgentAuditLogger
from config.settings import ANTHROPIC_API_KEY, CLAUDE_MODEL

# ── Tool registry ─────────────────────────────────────────────────────────────
TOOLS = [query_delta_lake, detect_anomalies, search_maintenance_docs, perform_rca_analysis]

# ── Claude model with tools bound ─────────────────────────────────────────────
_model = ChatAnthropic(
    model=CLAUDE_MODEL,
    api_key=ANTHROPIC_API_KEY,
    max_tokens=4096,
).bind_tools(TOOLS)


# ── Graph nodes ───────────────────────────────────────────────────────────────
def agent_node(state: AgentState) -> dict:
    """
    Core reasoning node.  Claude inspects the conversation and decides:
      a) Call a tool (returns AIMessage with tool_calls)
      b) Provide a final answer (returns AIMessage without tool_calls)
    """
    audit = AgentAuditLogger(session_id=state.get("session_id", str(uuid.uuid4())))
    step = state.get("step_count", 0) + 1

    system = SystemMessage(content=AGENT_SYSTEM_PROMPT)
    messages_with_system = [system] + list(state["messages"])

    t0 = time.monotonic()
    response: AIMessage = _model.invoke(messages_with_system)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    # Determine whether a tool was chosen or a final answer was produced
    if response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        audit.log_step(
            step_type="tool_call",
            tool_name=", ".join(tool_names),
            reasoning=response.content if isinstance(response.content, str) else "",
            inputs={"tool_calls": response.tool_calls},
            duration_ms=elapsed_ms,
        )
    else:
        audit.log_step(
            step_type="synthesis",
            reasoning=response.content if isinstance(response.content, str) else "",
            duration_ms=elapsed_ms,
        )

    return {"messages": [response], "step_count": step}


# ── Build the graph ───────────────────────────────────────────────────────────
def build_graph():
    """Compile and return the LangGraph agent graph."""
    tool_node = ToolNode(TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


# ── Public interface ──────────────────────────────────────────────────────────
_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_agent(question: str, session_id: str | None = None) -> str:
    """
    Run the agent on a natural language question and return the final response.

    Args:
        question:   The user's question about manufacturing quality/reliability.
        session_id: Optional session ID for audit trail continuity across calls.

    Returns:
        The agent's final synthesised response as a string.
    """
    sid = session_id or str(uuid.uuid4())
    graph = get_graph()

    initial_state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "sql_results": "",
        "anomaly_results": "",
        "vector_results": "",
        "session_id": sid,
        "step_count": 0,
    }

    final_state = graph.invoke(initial_state)

    # Extract the last AIMessage that is NOT a tool call (the final answer)
    for msg in reversed(final_state["messages"]):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            return msg.content if isinstance(msg.content, str) else str(msg.content)

    return "Agent completed without producing a final answer."
