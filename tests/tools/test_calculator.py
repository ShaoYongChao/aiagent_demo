import pytest

from app.tools.calculator import CalculatorTool


@pytest.mark.asyncio
async def test_calculator_evaluates_arithmetic():
    tool = CalculatorTool()
    assert await tool.run("2 + 3 * 4") == "14"


@pytest.mark.asyncio
async def test_calculator_handles_floats_and_parens():
    tool = CalculatorTool()
    assert await tool.run("(1 + 2) / 4") == "0.75"


@pytest.mark.asyncio
async def test_calculator_rejects_unsupported_expression():
    tool = CalculatorTool()
    result = await tool.run("__import__('os').system('echo hi')")
    assert result.startswith("Error:")


def test_calculator_has_name():
    assert CalculatorTool().name == "calculator"
