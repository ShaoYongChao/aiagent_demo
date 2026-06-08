import ast
import operator

from app.tools.base import BaseTool

_BIN_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class CalculatorTool(BaseTool):
    name = "calculator"

    async def run(self, input: str) -> str:
        try:
            tree = ast.parse(input, mode="eval")
            result = self._eval(tree.body)
        except Exception as exc:
            return f"Error: could not evaluate '{input}': {exc}"
        return str(result)

    def _eval(self, node: ast.AST):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPERATORS:
            left = self._eval(node.left)
            right = self._eval(node.right)
            return _BIN_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](self._eval(node.operand))
        raise ValueError(f"unsupported expression: {ast.dump(node)}")
