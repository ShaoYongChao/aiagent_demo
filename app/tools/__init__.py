from app.memory.base import BaseMemory
from app.tools.base import BaseTool
from app.tools.calculator import CalculatorTool
from app.tools.retrieval import RetrievalTool
from app.tools.search import SearchTool
from app.tools.web_reader import WebReaderTool


def build_default_tools(long_term_memory: BaseMemory) -> dict[str, BaseTool]:
    return {
        "calculator": CalculatorTool(),
        "search": SearchTool(),
        "web_reader": WebReaderTool(),
        "retrieval": RetrievalTool(long_term_memory),
    }
