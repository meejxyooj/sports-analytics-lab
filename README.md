# Agentic AI Projects Lab

A collection of agentic AI projects and examples built with the Anthropic Claude SDK.

## Overview

This repository demonstrates various patterns for building agentic AI systems:

- **Tool Use Agents** - Agents that use tools to accomplish tasks
- **Multi-step Reasoning** - Agents that break down complex problems
- **Data Analysis Agents** - Agents that analyze and summarize data
- **Research Agents** - Agents that gather and synthesize information

## Project Structure

```
.
├── src/
│   └── agents/
│       ├── __init__.py
│       ├── base_agent.py      # Base agent class
│       ├── tool_agent.py      # Tool-using agent
│       └── research_agent.py  # Research agent
├── tests/
│   ├── __init__.py
│   ├── test_base_agent.py
│   └── test_tool_agent.py
├── examples/
│   └── run_agent.py
├── pyproject.toml
└── README.md
```

## Setup

```bash
pip install -e ".[dev]"
```

## Usage

```python
from agents import BaseAgent

agent = BaseAgent(model="claude-sonnet-4-6")
response = agent.run("Analyze this dataset and provide insights")
print(response)
```

## Running Tests

```bash
pytest tests/
```

## Linting

```bash
ruff check src/ tests/
```

## Environment Variables

- `ANTHROPIC_API_KEY` - Your Anthropic API key (required for live agent runs)
