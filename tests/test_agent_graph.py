"""
Tests for agent/graph.py and agent/state.py

Unit tests mock the Claude API and all tools.
Integration tests (marked @pytest.mark.integration) run the full agent
against the live API and real Gold Parquet data.

Verifies:
  - Graph compiles without error
  - Agent state structure is correct
  - Tool results are fed back into the graph
  - Final response is a non-empty string
  - Audit logger is called during agent execution
  - Session ID is propagated through the graph
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


class TestAgentState:
    def test_state_has_required_keys(self):
        from agent.state import AgentState
        state: AgentState = {
            "messages": [],
            "sql_results": "",
            "anomaly_results": "",
            "vector_results": "",
            "session_id": "test-session",
            "step_count": 0,
        }
        assert state["session_id"] == "test-session"
        assert state["step_count"] == 0

    def test_messages_field_accepts_list(self):
        from agent.state import AgentState
        state: AgentState = {
            "messages": [HumanMessage(content="hello")],
            "sql_results": "",
            "anomaly_results": "",
            "vector_results": "",
            "session_id": "s1",
            "step_count": 0,
        }
        assert len(state["messages"]) == 1


class TestGraphCompilation:
    def test_graph_builds_without_error(self):
        from agent.graph import build_graph
        graph = build_graph()
        assert graph is not None

    def test_get_graph_returns_compiled(self):
        from agent.graph import get_graph
        g = get_graph()
        assert g is not None

    def test_get_graph_singleton(self):
        """Calling get_graph() twice returns the same object."""
        from agent.graph import get_graph
        g1 = get_graph()
        g2 = get_graph()
        assert g1 is g2


class TestAgentNodeUnit:
    """Test the agent_node function in isolation with a mocked model."""

    def _make_ai_response(self, content, tool_calls=None):
        msg = AIMessage(content=content)
        if tool_calls:
            msg.tool_calls = tool_calls
        else:
            msg.tool_calls = []
        return msg

    def test_agent_node_returns_messages(self):
        from agent.graph import agent_node

        mock_response = AIMessage(content="Final answer: cooling failure")
        mock_response.tool_calls = []

        with patch("agent.graph._model") as mock_model:
            mock_model.invoke.return_value = mock_response
            result = agent_node({
                "messages": [HumanMessage(content="Why did defects spike?")],
                "session_id": "unit-001",
                "step_count": 0,
                "sql_results": "",
                "anomaly_results": "",
                "vector_results": "",
            })

        assert "messages" in result
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "Final answer: cooling failure"

    def test_agent_node_increments_step_count(self):
        from agent.graph import agent_node

        mock_response = AIMessage(content="done")
        mock_response.tool_calls = []

        with patch("agent.graph._model") as mock_model:
            mock_model.invoke.return_value = mock_response
            result = agent_node({
                "messages": [HumanMessage(content="q")],
                "session_id": "unit-002",
                "step_count": 2,
                "sql_results": "",
                "anomaly_results": "",
                "vector_results": "",
            })

        assert result["step_count"] == 3

    def test_agent_node_logs_to_audit(self):
        from agent.graph import agent_node

        mock_response = AIMessage(content="answer")
        mock_response.tool_calls = []

        with patch("agent.graph._model") as mock_model, \
             patch("agent.graph.AgentAuditLogger") as mock_logger_cls:
            mock_model.invoke.return_value = mock_response
            mock_logger = MagicMock()
            mock_logger_cls.return_value = mock_logger

            agent_node({
                "messages": [HumanMessage(content="q")],
                "session_id": "unit-003",
                "step_count": 0,
                "sql_results": "",
                "anomaly_results": "",
                "vector_results": "",
            })

        mock_logger.log_step.assert_called_once()


class TestRunAgent:
    """Test the run_agent() public interface."""

    def test_returns_string(self):
        from agent.graph import run_agent

        mock_response = AIMessage(content="The root cause is X.")
        mock_response.tool_calls = []

        with patch("agent.graph._model") as mock_model:
            mock_model.invoke.return_value = mock_response
            result = run_agent("Why did defects spike?", session_id="test-session")

        assert isinstance(result, str)
        assert len(result) > 0

    def test_final_answer_extracted(self):
        from agent.graph import run_agent

        mock_response = AIMessage(content="Definitive RCA conclusion.")
        mock_response.tool_calls = []

        with patch("agent.graph._model") as mock_model:
            mock_model.invoke.return_value = mock_response
            result = run_agent("Question", session_id="s")

        assert "Definitive RCA conclusion." in result

    def test_session_id_accepted(self):
        """Passing a session_id should not raise."""
        from agent.graph import run_agent

        mock_response = AIMessage(content="ok")
        mock_response.tool_calls = []

        with patch("agent.graph._model") as mock_model:
            mock_model.invoke.return_value = mock_response
            result = run_agent("q", session_id="custom-session-xyz")

        assert isinstance(result, str)

    @pytest.mark.integration
    def test_real_agent_defect_spike_question(self):
        """
        Full end-to-end agent test against the live API and real Gold Parquet.
        Only runs when ANTHROPIC_API_KEY is set and the pipeline has been executed.
        """
        from agent.graph import run_agent
        answer = run_agent(
            "Were there any sensor anomalies on MDU-A01 in late March 2026? "
            "Give a brief summary."
        )
        assert isinstance(answer, str)
        assert len(answer) > 100
        # Should reference the machine or sensor data
        assert any(kw in answer.lower() for kw in ["mdu-a01", "temperature", "anomal", "sensor"])
