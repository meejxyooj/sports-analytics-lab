"""Tool-using agent for agentic AI workflows."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .base_agent import BaseAgent, Message


@dataclass
class Tool:
    """Represents a tool that can be called by the agent."""

    name: str
    description: str
    func: Callable[..., Any]
    input_schema: dict[str, Any] = field(default_factory=dict)

    def to_anthropic_format(self) -> dict[str, Any]:
        """Convert tool to Anthropic API format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema or {"type": "object", "properties": {}},
        }

    def call(self, **kwargs: Any) -> Any:
        """Execute the tool with the given arguments."""
        return self.func(**kwargs)


@dataclass
class ToolAgent(BaseAgent):
    """An agent that can use tools to accomplish tasks."""

    tools: list[Tool] = field(default_factory=list)
    max_iterations: int = 10

    def add_tool(self, tool: Tool) -> None:
        """Register a tool with the agent."""
        self.tools.append(tool)

    def run(self, user_message: str) -> str:
        """Run the agent with tool-use support (agentic loop)."""
        self.conversation_history.append(Message(role="user", content=user_message))

        for _ in range(self.max_iterations):
            response, tool_calls = self._call_api_with_tools()

            if not tool_calls:
                self.conversation_history.append(Message(role="assistant", content=response))
                return response

            # Process tool calls and continue the loop
            tool_results = []
            for tool_call in tool_calls:
                result = self._execute_tool(tool_call)
                tool_results.append(result)

            self.conversation_history.append(
                Message(role="assistant", content=f"[Tool calls made]\n{response}")
            )
            self.conversation_history.append(
                Message(role="user", content=f"[Tool results]\n{tool_results}")
            )

        return "Max iterations reached without a final answer."

    def _call_api_with_tools(self) -> tuple[str, list[dict[str, Any]]]:
        """Call API with tools enabled. Returns (text_response, tool_calls)."""
        try:
            import anthropic
        except ImportError as err:
            raise ImportError("anthropic package is required. Run: pip install anthropic") from err

        client = anthropic.Anthropic()
        messages = [{"role": msg.role, "content": msg.content} for msg in self.conversation_history]
        tools = [t.to_anthropic_format() for t in self.tools]

        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=messages,
            tools=tools if tools else anthropic.NOT_GIVEN,
        )

        text_parts = [block.text for block in response.content if hasattr(block, "text")]
        tool_calls = [
            {"name": block.name, "input": block.input}
            for block in response.content
            if block.type == "tool_use"
        ]

        return "\n".join(text_parts), tool_calls

    def _execute_tool(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        """Find and execute a tool by name."""
        tool_name = tool_call["name"]
        tool_input = tool_call.get("input", {})

        for tool in self.tools:
            if tool.name == tool_name:
                try:
                    result = tool.call(**tool_input)
                    return {"tool": tool_name, "result": result, "error": None}
                except Exception as e:
                    return {"tool": tool_name, "result": None, "error": str(e)}

        return {"tool": tool_name, "result": None, "error": f"Tool '{tool_name}' not found"}
