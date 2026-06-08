import pytest

from app.agents.agent import Agent
from app.tools.calculator import CalculatorTool
from app.tools.search import SearchTool
from tests.fakes import FakeLLMClient


@pytest.mark.asyncio
async def test_agent_runs_end_to_end_to_a_final_answer():
    """Agent 能够完整地从规划到最终答案。"""
    fake_llm = FakeLLMClient(
        [
            "Compute 2 + 2",                   # planner
            "TOOL: calculator\nINPUT: 2 + 2",  # executor
            "SUCCESS",                          # reflection judgement
            "The answer is 4.",                 # reflection final-answer synthesis
        ]
    )
    tools = {"calculator": CalculatorTool()}
    agent = Agent(fake_llm, tools)

    answer, steps = await agent.run("What is 2 + 2?")

    assert answer == "The answer is 4."
    assert [step.action for step in steps] == ["calculator(2 + 2)"]
    assert [step.status for step in steps] == ["success"]


@pytest.mark.asyncio
async def test_agent_replans_after_a_failed_step_then_succeeds():
    """Agent 在失败后能够自动重新规划并继续执行。"""
    fake_llm = FakeLLMClient(
        [
            "Search for unicorns",                  # planner attempt 1
            "TOOL: search\nINPUT: unicorns",        # executor attempt 1
            "FAILURE",                               # reflection judgement: fail
            "Calculate 1 + 1",                       # planner replan
            "TOOL: calculator\nINPUT: 1 + 1",        # executor attempt 2
            "SUCCESS",                               # reflection judgement: success
            "The answer is 2.",                      # final-answer synthesis
        ]
    )
    tools = {"search": SearchTool(), "calculator": CalculatorTool()}
    agent = Agent(fake_llm, tools)

    answer, steps = await agent.run("What is 1 + 1?")

    assert answer == "The answer is 2."
    assert [step.status for step in steps] == ["failure", "success"]
    assert [step.action for step in steps] == ["search(unicorns)", "calculator(1 + 1)"]


@pytest.mark.asyncio
async def test_agent_gives_up_after_max_replans():
    """Agent 在超过最大重规划次数后会直接生成最终答案。"""
    fake_llm = FakeLLMClient(
        [
            "Step 1",                     # planner attempt 1
            "TOOL: search\nINPUT: test1", # executor attempt 1
            "FAILURE",                     # reflection judgement: fail
            "Step 2",                     # planner replan
            "TOOL: search\nINPUT: test2", # executor attempt 2
            "FAILURE",                     # reflection judgement: fail again
            "Step 3",                     # planner second replan
            "TOOL: search\nINPUT: test3", # executor attempt 3
            "FAILURE",                     # reflection judgement: fail again (超过 MAX_REPLANS=2)
            "I tried but couldn't complete the task.",  # final-answer with note
        ]
    )
    tools = {"search": SearchTool()}
    agent = Agent(fake_llm, tools)

    answer, steps = await agent.run("Test question")

    assert answer == "I tried but couldn't complete the task."
    # 应该有 3 步（三次失败）
    assert len(steps) == 3
    assert all(step.status == "failure" for step in steps)
