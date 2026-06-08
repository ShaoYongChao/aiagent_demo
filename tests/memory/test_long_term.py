import pytest

from app.memory.long_term import LongTermMemory, get_collection


@pytest.fixture
def memory(tmp_path):
    collection = get_collection(str(tmp_path), name="test_collection")
    return LongTermMemory(collection)


@pytest.mark.asyncio
async def test_long_term_memory_search_finds_relevant_document(memory):
    await memory.save("LangGraph is a library for building stateful agent workflows.")
    await memory.save("ChromaDB is a vector database used to store embeddings.")

    results = await memory.search("vector database for embeddings", top_k=1)

    assert results
    assert "ChromaDB" in results[0]


@pytest.mark.asyncio
async def test_long_term_memory_retrieve_returns_saved_documents(memory):
    await memory.save("first document")
    await memory.save("second document")

    results = await memory.retrieve(limit=10)

    assert sorted(results) == ["first document", "second document"]


@pytest.mark.asyncio
async def test_long_term_memory_search_returns_empty_for_empty_collection(memory):
    results = await memory.search("anything", top_k=3)
    assert results == []
