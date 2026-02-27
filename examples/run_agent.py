"""Example: Running an agentic AI workflow."""

import os

from agents import BaseAgent, ResearchAgent, ToolAgent
from agents.tool_agent import Tool


def example_base_agent() -> None:
    """Run a simple base agent example."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Skipping live API example (ANTHROPIC_API_KEY not set)")
        return

    agent = BaseAgent(system_prompt="You are a concise assistant. Answer in one sentence.")
    response = agent.run("What is agentic AI?")
    print(f"BaseAgent response: {response}")


def example_tool_agent() -> None:
    """Run a tool-using agent example."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Skipping live API example (ANTHROPIC_API_KEY not set)")
        return

    agent = ToolAgent()

    # Register a simple calculator tool
    agent.add_tool(
        Tool(
            name="calculate",
            description="Perform a mathematical calculation",
            func=lambda expression: str(eval(expression)),  # noqa: S307
            input_schema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A math expression to evaluate, e.g. '2 + 2'",
                    }
                },
                "required": ["expression"],
            },
        )
    )

    response = agent.run("What is 137 * 42 + 18?")
    print(f"ToolAgent response: {response}")


def example_research_agent() -> None:
    """Run a research agent example."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Skipping live API example (ANTHROPIC_API_KEY not set)")
        return

    agent = ResearchAgent()
    report = agent.research("large language models and agentic AI")
    print(f"ResearchAgent report:\n{report}")


if __name__ == "__main__":
    print("=== Agentic AI Lab Examples ===\n")
    example_base_agent()
    example_tool_agent()
    example_research_agent()
