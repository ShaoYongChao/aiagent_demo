from typing import Optional

import asyncpg

from app.memory.base import BaseMemory

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversation_turns (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


async def init_short_term_schema(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        await conn.execute(_SCHEMA)


class ShortTermMemory(BaseMemory):
    """单个会话的近期对话轮次，持久化存储于 PostgreSQL。"""

    def __init__(self, pool: asyncpg.Pool, session_id: str):
        self._pool = pool
        self._session_id = session_id

    async def save(self, content: str, metadata: Optional[dict] = None) -> None:
        role = (metadata or {}).get("role", "user")
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO conversation_turns (session_id, role, content) "
                "VALUES ($1, $2, $3)",
                self._session_id,
                role,
                content,
            )

    async def retrieve(self, limit: int = 10) -> list[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT role, content FROM conversation_turns "
                "WHERE session_id = $1 ORDER BY created_at DESC LIMIT $2",
                self._session_id,
                limit,
            )
        return [f"{row['role']}: {row['content']}" for row in reversed(rows)]

    async def search(self, query: str, top_k: int = 5) -> list[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT role, content FROM conversation_turns "
                "WHERE session_id = $1 AND content ILIKE $2 "
                "ORDER BY created_at ASC LIMIT $3",
                self._session_id,
                f"%{query}%",
                top_k,
            )
        return [f"{row['role']}: {row['content']}" for row in rows]
