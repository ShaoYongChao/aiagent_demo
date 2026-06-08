from app.memory.base import BaseMemory
from app.tools.base import BaseTool


class RetrievalTool(BaseTool):
    """查询长期记忆向量存储，获取相关文档。"""

    name = "retrieval"

    def __init__(self, memory: BaseMemory):
        self._memory = memory

    async def run(self, input: str) -> str:
        results = await self._memory.search(input, top_k=3)
        if not results:
            return "长期记忆中没有找到相关文档。"
        return "\n".join(f"- {doc}" for doc in results)
