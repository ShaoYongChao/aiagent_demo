import pytest

from app.tools.search import SearchTool


@pytest.mark.asyncio
async def test_search_tool_returns_mock_results_mentioning_query():
    tool = SearchTool()
    result = await tool.run("AI agents")
    assert "[mock=True]" in result
    assert "AI agents" in result


def test_search_tool_has_name():
    assert SearchTool().name == "search"
