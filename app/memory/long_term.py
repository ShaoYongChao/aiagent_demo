import asyncio
import uuid
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from app.memory.base import BaseMemory


def get_collection(persist_dir: str, name: str = "long_term_memory"):
    """使用本地嵌入模型返回一个持久化的 Chroma 集合（无需外部 API 密钥）。"""
    client = chromadb.PersistentClient(path=persist_dir)
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()
    return client.get_or_create_collection(name=name, embedding_function=embedding_fn)


class LongTermMemory(BaseMemory):
    """基于 Chroma 集合的语义化长期知识存储。"""

    def __init__(self, collection):
        self._collection = collection

    async def save(self, content: str, metadata: Optional[dict] = None) -> None:
        doc_id = str(uuid.uuid4())
        await asyncio.to_thread(
            self._collection.add,
            ids=[doc_id],
            documents=[content],
            metadatas=[metadata if metadata else None],
        )

    async def search(self, query: str, top_k: int = 5) -> list[str]:
        if await asyncio.to_thread(self._collection.count) == 0:
            return []
        result = await asyncio.to_thread(
            self._collection.query, query_texts=[query], n_results=top_k
        )
        documents = result.get("documents") or [[]]
        return list(documents[0])

    async def retrieve(self, limit: int = 10) -> list[str]:
        result = await asyncio.to_thread(self._collection.get, limit=limit)
        return list(result.get("documents") or [])
