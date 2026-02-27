"""Research agent that gathers and synthesizes information."""

from dataclasses import dataclass, field

from .tool_agent import Tool, ToolAgent


def _fetch_web_content(url: str) -> str:
    """Placeholder tool: fetch content from a URL."""
    return f"[Simulated content from {url}]"


def _search_web(query: str) -> list[str]:
    """Placeholder tool: search the web for a query."""
    return [
        f"Result 1 for '{query}': Example article about {query}",
        f"Result 2 for '{query}': Another resource on {query}",
        f"Result 3 for '{query}': Research paper on {query}",
    ]


def _summarize_text(text: str, max_words: int = 100) -> str:
    """Placeholder tool: summarize a block of text."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."


@dataclass
class ResearchAgent(ToolAgent):
    """An agent specialized for research tasks."""

    research_topic: str = ""
    sources: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Register built-in research tools."""
        self.system_prompt = (
            "You are an expert research assistant. Your goal is to gather, "
            "analyze, and synthesize information on topics provided by the user. "
            "Use the available tools to find and process information, then provide "
            "a comprehensive, well-structured summary."
        )
        self._register_research_tools()

    def _register_research_tools(self) -> None:
        """Register the default set of research tools."""
        self.add_tool(
            Tool(
                name="search_web",
                description="Search the web for information on a query",
                func=_search_web,
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The search query"},
                    },
                    "required": ["query"],
                },
            )
        )
        self.add_tool(
            Tool(
                name="fetch_web_content",
                description="Fetch and read the content of a web page",
                func=_fetch_web_content,
                input_schema={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "The URL to fetch"},
                    },
                    "required": ["url"],
                },
            )
        )
        self.add_tool(
            Tool(
                name="summarize_text",
                description="Summarize a block of text to a given word count",
                func=_summarize_text,
                input_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "The text to summarize"},
                        "max_words": {
                            "type": "integer",
                            "description": "Maximum word count for summary",
                        },
                    },
                    "required": ["text"],
                },
            )
        )

    def research(self, topic: str) -> str:
        """Conduct research on a topic and return a summary."""
        self.research_topic = topic
        prompt = (
            f"Please research the following topic comprehensively: {topic}\n\n"
            "Use the available tools to search for information, fetch relevant pages, "
            "and synthesize your findings into a detailed report."
        )
        return self.run(prompt)
