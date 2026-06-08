import asyncpg
import pytest_asyncio

from app.memory.short_term import init_short_term_schema

TEST_DATABASE_URL = "postgresql://agent:agent@localhost:5432/agent"


@pytest_asyncio.fixture
async def pg_pool():
    pool = await asyncpg.create_pool(TEST_DATABASE_URL)
    await init_short_term_schema(pool)
    yield pool
    async with pool.acquire() as conn:
        await conn.execute("TRUNCATE conversation_turns")
    await pool.close()
