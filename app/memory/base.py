from abc import ABC, abstractmethod
from typing import Optional


class BaseMemory(ABC):
    @abstractmethod
    async def save(self, content: str, metadata: Optional[dict] = None) -> None:
        ...

    @abstractmethod
    async def search(self, query: str, top_k: int = 5) -> list[str]:
        ...

    @abstractmethod
    async def retrieve(self, limit: int = 10) -> list[str]:
        ...
