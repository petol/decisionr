from langchain_tavily import TavilySearch


def build_search_tool(max_results: int = 5) -> TavilySearch:
    """Return a configured TavilySearch tool."""
    return TavilySearch(
        max_results=max_results,
        include_answer=True,
        search_depth="advanced",
    )
