"""测试各个工作流步骤（PlannerStep、ExecutorStep 等）。"""

import pytest

from app.workflows.steps import PlannerStep, ExecutorStep, ToolCallerStep, ReflectionStep
from app.tools.calculator import CalculatorTool
from app.tools.search import SearchTool
from tests.fakes import FakeLLMClient


class TestPlannerStep:
    """测试规划步骤。"""

    @pytest.mark.asyncio
    async def test_decompose_parses_multiline_response(self):
        """能够把 LLM 的多行响应解析成步骤清单。"""
        fake_llm = FakeLLMClient(["Search for X\nCalculate Y\nSummarize the result"])
        planner = PlannerStep(fake_llm)

        plan = await planner.decompose("What is X plus Y?")

        assert plan == ["Search for X", "Calculate Y", "Summarize the result"]

    @pytest.mark.asyncio
    async def test_decompose_strips_bullet_and_number_prefixes(self):
        """能够去掉步骤前的编号和列表标记。"""
        fake_llm = FakeLLMClient(["1. Search for X\n- Calculate Y\n• Summarize"])
        planner = PlannerStep(fake_llm)

        plan = await planner.decompose("Question")

        assert plan == ["Search for X", "Calculate Y", "Summarize"]

    @pytest.mark.asyncio
    async def test_decompose_falls_back_to_question_when_empty(self):
        """当 LLM 返回空时，就直接用问题作为计划。"""
        fake_llm = FakeLLMClient([""])
        planner = PlannerStep(fake_llm)

        plan = await planner.decompose("Do the thing")

        assert plan == ["Do the thing"]

    @pytest.mark.asyncio
    async def test_decompose_includes_failure_context_when_replanning(self):
        """重新规划时，会在提示词中包含之前的失败信息。"""
        fake_llm = FakeLLMClient(["Try a different search query"])
        planner = PlannerStep(fake_llm)
        failure_context = {
            "plan": ["Search for unicorns"],
            "failed_step": "Search for unicorns",
            "failure_reason": "no results found",
        }

        plan = await planner.decompose("Question", failure_context)

        assert plan == ["Try a different search query"]
        # 验证提示词中包含了失败信息
        _, user_prompt = fake_llm.calls[0]
        assert "Search for unicorns" in user_prompt
        assert "no results found" in user_prompt


class TestExecutorStep:
    """测试执行步骤。"""

    @pytest.mark.asyncio
    async def test_decide_tool_parses_tool_and_input(self):
        """能够从 LLM 的响应中提取工具名和输入。"""
        fake_llm = FakeLLMClient(["TOOL: calculator\nINPUT: 2 + 2"])
        tools = {"calculator": CalculatorTool()}
        executor = ExecutorStep(fake_llm, tools)

        tool_name, tool_input = await executor.decide_tool("Calculate something")

        assert tool_name == "calculator"
        assert tool_input == "2 + 2"

    @pytest.mark.asyncio
    async def test_decide_tool_falls_back_to_default_when_invalid(self):
        """当 LLM 指定了无效工具时，会回退到默认工具。"""
        fake_llm = FakeLLMClient(["TOOL: invalid_tool\nINPUT: something"])
        tools = {"calculator": CalculatorTool(), "search": SearchTool()}
        executor = ExecutorStep(fake_llm, tools)

        tool_name, tool_input = await executor.decide_tool("Step")

        # 第一个工具是默认值
        assert tool_name == "calculator"
        assert tool_input == "something"

    @pytest.mark.asyncio
    async def test_decide_tool_extracts_input_even_without_tool_prefix(self):
        """即使没有 TOOL: 前缀，也能提取输入。"""
        fake_llm = FakeLLMClient(["INPUT: search for cats"])
        tools = {"calculator": CalculatorTool()}
        executor = ExecutorStep(fake_llm, tools)

        tool_name, tool_input = await executor.decide_tool("Step")

        assert tool_name == "calculator"  # 默认工具
        assert tool_input == "search for cats"


class TestToolCallerStep:
    """测试工具调用步骤。"""

    @pytest.mark.asyncio
    async def test_run_tool_succeeds(self):
        """能够成功运行工具。"""
        tools = {"calculator": CalculatorTool()}
        tool_caller = ToolCallerStep(tools)

        observation, status = await tool_caller.run_tool("calculator", "2 + 2")

        assert observation == "4"
        assert status == "success"

    @pytest.mark.asyncio
    async def test_run_tool_handles_errors(self):
        """工具失败时能够捕获错误。"""
        class BrokenTool:
            name = "broken"
            async def run(self, input):
                raise ValueError("Tool is broken")
        
        tools = {"broken": BrokenTool()}
        tool_caller = ToolCallerStep(tools)

        observation, status = await tool_caller.run_tool("broken", "test")

        assert "error" in observation.lower()
        assert status == "failure"


class TestReflectionStep:
    """测试反思步骤。"""

    @pytest.mark.asyncio
    async def test_judge_step_returns_true_for_success(self):
        """SUCCESS 响应应该返回 True。"""
        fake_llm = FakeLLMClient(["SUCCESS"])
        reflection = ReflectionStep(fake_llm)

        succeeded = await reflection.judge_step("action", "observation")

        assert succeeded is True

    @pytest.mark.asyncio
    async def test_judge_step_returns_false_for_failure(self):
        """FAILURE 响应应该返回 False。"""
        fake_llm = FakeLLMClient(["FAILURE"])
        reflection = ReflectionStep(fake_llm)

        succeeded = await reflection.judge_step("action", "observation")

        assert succeeded is False

    @pytest.mark.asyncio
    async def test_synthesize_answer_generates_from_steps(self):
        """能够从步骤记录生成最终答案。"""
        from app.schemas.agent import StepRecord

        fake_llm = FakeLLMClient(["The final answer is 42"])
        reflection = ReflectionStep(fake_llm)
        steps = [
            StepRecord(
                thought="think",
                action="calculate(2+2)",
                observation="4",
                status="success",
            ),
        ]

        answer = await reflection.synthesize_answer("What is 2+2?", steps)

        assert answer == "The final answer is 42"
