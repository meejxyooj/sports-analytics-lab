"""Base agent class for agentic AI workflows."""

from dataclasses import dataclass, field
from typing import Any

try:
    import anthropic
except ImportError:
    anthropic = None  # type: ignore[assignment]


@dataclass
class Message:
    role: str
    content: str


@dataclass
class AgentConfig:
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    system_prompt: str = "You are a helpful AI assistant."
    temperature: float = 1.0


@dataclass
class BaseAgent:
    """A base agent that wraps the Anthropic Claude API."""

    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    system_prompt: str = "You are a helpful AI assistant."
    conversation_history: list[Message] = field(default_factory=list)

    def run(self, user_message: str) -> str:
        """Send a message and get a response from the agent."""
        self.conversation_history.append(Message(role="user", content=user_message))
        response = self._call_api()
        self.conversation_history.append(Message(role="assistant", content=response))
        return response

    def _call_api(self) -> str:
        """Call the Anthropic API with the current conversation history."""
        if anthropic is None:
            raise ImportError("anthropic package is required. Run: pip install anthropic")

        client = anthropic.Anthropic()
        messages = [{"role": msg.role, "content": msg.content} for msg in self.conversation_history]

        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=messages,
        )
        return response.content[0].text

    def reset(self) -> None:
        """Clear the conversation history."""
        self.conversation_history = []

    def get_history(self) -> list[dict[str, Any]]:
        """Return conversation history as a list of dicts."""
        return [{"role": msg.role, "content": msg.content} for msg in self.conversation_history]
