import pytest

from app.tools.retrieval import RetrievalTool


class _FakeMemory:
    def __init__(self, results):
        self._results = results

    async def search(self, query, top_k=5):
        return self._results


@pytest.mark.asyncio
async def test_retrieval_tool_formats_search_results():
    tool = RetrievalTool(_FakeMemory(["doc one", "doc two"]))

    result = await tool.run("query")

    assert result == "- doc one\n- doc two"


@pytest.mark.asyncio
async def test_retrieval_tool_handles_no_results():
    tool = RetrievalTool(_FakeMemory([]))

    result = await tool.run("query")

    assert result == "No relevant documents found in long-term memory."


def test_retrieval_tool_has_name():
    assert RetrievalTool(_FakeMemory([])).name == "retrieval"
