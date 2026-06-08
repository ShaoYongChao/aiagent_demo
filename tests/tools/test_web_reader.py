import pytest

from app.tools.web_reader import WebReaderTool


@pytest.mark.asyncio
async def test_web_reader_tool_returns_mock_content_for_url():
    tool = WebReaderTool()
    result = await tool.run("https://example.com/article")
    assert "[mock=True]" in result
    assert "https://example.com/article" in result


def test_web_reader_tool_has_name():
    assert WebReaderTool().name == "web_reader"
