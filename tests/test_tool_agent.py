"""Tests for ToolAgent."""

from agents.tool_agent import Tool, ToolAgent


class TestTool:
    def test_tool_creation(self):
        def my_func(x: int) -> int:
            return x * 2

        tool = Tool(
            name="double",
            description="Doubles a number",
            func=my_func,
            input_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
        )
        assert tool.name == "double"
        assert tool.description == "Doubles a number"

    def test_tool_call(self):
        tool = Tool(
            name="add",
            description="Adds two numbers",
            func=lambda a, b: a + b,
        )
        result = tool.call(a=3, b=4)
        assert result == 7

    def test_to_anthropic_format(self):
        tool = Tool(
            name="greet",
            description="Says hello",
            func=lambda name: f"Hello, {name}!",
            input_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
        fmt = tool.to_anthropic_format()
        assert fmt["name"] == "greet"
        assert fmt["description"] == "Says hello"
        assert "input_schema" in fmt

    def test_to_anthropic_format_default_schema(self):
        tool = Tool(name="noop", description="Does nothing", func=lambda: None)
        fmt = tool.to_anthropic_format()
        assert fmt["input_schema"] == {"type": "object", "properties": {}}


class TestToolAgent:
    def test_add_tool(self):
        agent = ToolAgent()
        tool = Tool(name="test", description="Test tool", func=lambda: None)
        agent.add_tool(tool)
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "test"

    def test_execute_tool_success(self):
        agent = ToolAgent()
        tool = Tool(
            name="multiply",
            description="Multiplies two numbers",
            func=lambda x, y: x * y,
        )
        agent.add_tool(tool)

        result = agent._execute_tool({"name": "multiply", "input": {"x": 3, "y": 5}})
        assert result["result"] == 15
        assert result["error"] is None

    def test_execute_tool_not_found(self):
        agent = ToolAgent()
        result = agent._execute_tool({"name": "nonexistent", "input": {}})
        assert result["result"] is None
        assert "not found" in result["error"]

    def test_execute_tool_error_handling(self):
        def failing_func() -> None:
            raise ValueError("Something went wrong")

        agent = ToolAgent()
        tool = Tool(name="fail", description="Fails", func=failing_func)
        agent.add_tool(tool)

        result = agent._execute_tool({"name": "fail", "input": {}})
        assert result["result"] is None
        assert "Something went wrong" in result["error"]
