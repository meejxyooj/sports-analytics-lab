"""Tests for BaseAgent."""

from unittest.mock import MagicMock, patch

import pytest

from agents.base_agent import BaseAgent, Message


class TestMessage:
    def test_message_creation(self):
        msg = Message(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"


class TestBaseAgent:
    def test_default_initialization(self):
        agent = BaseAgent()
        assert agent.model == "claude-sonnet-4-6"
        assert agent.max_tokens == 4096
        assert agent.conversation_history == []

    def test_custom_initialization(self):
        agent = BaseAgent(model="claude-opus-4-6", max_tokens=8192)
        assert agent.model == "claude-opus-4-6"
        assert agent.max_tokens == 8192

    def test_reset_clears_history(self):
        agent = BaseAgent()
        agent.conversation_history = [Message(role="user", content="test")]
        agent.reset()
        assert agent.conversation_history == []

    def test_get_history_returns_dicts(self):
        agent = BaseAgent()
        agent.conversation_history = [
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi there!"),
        ]
        history = agent.get_history()
        assert len(history) == 2
        assert history[0] == {"role": "user", "content": "Hello"}
        assert history[1] == {"role": "assistant", "content": "Hi there!"}

    @patch("agents.base_agent.anthropic")
    def test_run_adds_messages_to_history(self, mock_anthropic):
        mock_client = MagicMock()
        mock_anthropic.Anthropic.return_value = mock_client
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Test response")]
        mock_client.messages.create.return_value = mock_response

        agent = BaseAgent()
        result = agent.run("Hello, agent!")

        assert result == "Test response"
        assert len(agent.conversation_history) == 2
        assert agent.conversation_history[0].role == "user"
        assert agent.conversation_history[0].content == "Hello, agent!"
        assert agent.conversation_history[1].role == "assistant"
        assert agent.conversation_history[1].content == "Test response"

    def test_run_raises_if_anthropic_not_installed(self):
        with patch("agents.base_agent.anthropic", None):
            agent = BaseAgent()
            with pytest.raises(ImportError, match="anthropic package is required"):
                agent.run("test")
