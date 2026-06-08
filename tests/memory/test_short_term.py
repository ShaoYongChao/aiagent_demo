import pytest

from app.memory.short_term import ShortTermMemory


@pytest.mark.asyncio
async def test_short_term_memory_save_and_retrieve_in_order(pg_pool):
    memory = ShortTermMemory(pg_pool, session_id="session-1")

    await memory.save("hello", metadata={"role": "user"})
    await memory.save("hi there", metadata={"role": "assistant"})

    history = await memory.retrieve(limit=10)

    assert history == ["user: hello", "assistant: hi there"]


@pytest.mark.asyncio
async def test_short_term_memory_retrieve_respects_limit(pg_pool):
    memory = ShortTermMemory(pg_pool, session_id="session-2")
    for i in range(5):
        await memory.save(f"message {i}", metadata={"role": "user"})

    history = await memory.retrieve(limit=2)

    assert history == ["user: message 3", "user: message 4"]


@pytest.mark.asyncio
async def test_short_term_memory_search_filters_by_content(pg_pool):
    memory = ShortTermMemory(pg_pool, session_id="session-3")
    await memory.save("the weather is nice today", metadata={"role": "user"})
    await memory.save("tell me a joke", metadata={"role": "user"})

    results = await memory.search("weather")

    assert results == ["user: the weather is nice today"]


@pytest.mark.asyncio
async def test_short_term_memory_isolates_sessions(pg_pool):
    memory_a = ShortTermMemory(pg_pool, session_id="session-a")
    memory_b = ShortTermMemory(pg_pool, session_id="session-b")

    await memory_a.save("a's message", metadata={"role": "user"})
    await memory_b.save("b's message", metadata={"role": "user"})

    assert await memory_a.retrieve() == ["user: a's message"]
    assert await memory_b.retrieve() == ["user: b's message"]
