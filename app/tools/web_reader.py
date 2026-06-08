from app.tools.base import BaseTool


class WebReaderTool(BaseTool):
    """模拟的网页读取器。后续可替换为真实的 httpx+解析器后端实现，
    而无需改动 BaseTool 接口。"""

    name = "web_reader"

    async def run(self, input: str) -> str:
        return (
            f"[mock=True] 从 '{input}' 获取的模拟页面内容："
            "描述页面虚拟占位文本。"
        )
