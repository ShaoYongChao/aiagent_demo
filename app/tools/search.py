from app.tools.base import BaseTool


class SearchTool(BaseTool):
    """模拟的外部知识搜索。后续可替换为真实的后端实现
    （例如 DuckDuckGo），而无需改动 BaseTool 接口。"""

    name = "search"

    async def run(self, input: str) -> str:
        return (
            f"[mock=True] '{input}' 的搜索结果：\n"
            f"1. 讨论 {input} 的模拟结果 A\n"
            f"2. 讨论 {input} 的模拟结果 B"
        )
