"""多步 AI Agent 执行引擎。

用简单的循环来实现 agent 的规划-执行-反思流程。
最初是用 LangGraph 的，后来改成这样更直接一些。
"""

from app.llm.client import LLMClient
from app.schemas.agent import StepRecord
from app.tools.base import BaseTool
from app.workflows.steps import (
    ExecutorStep,
    PlannerStep,
    ReflectionStep,
    ToolCallerStep,
    MAX_REPLANS,
)


class Agent:
    """
    多步 Agent：plan → execute → reflect → replan if needed → answer
    """

    def __init__(self, llm_client, tools, max_replans=None):
        self.llm_client = llm_client
        self.tools = tools
        # 如果没传 max_replans，就用默认的
        self.max_replans = max_replans if max_replans is not None else MAX_REPLANS

        # 四个步骤的执行器
        self.planner = PlannerStep(llm_client)
        self.executor = ExecutorStep(llm_client, tools)
        self.tool_caller = ToolCallerStep(tools)
        self.reflection = ReflectionStep(llm_client)

    async def run(self, question):
        """
        从问题开始，通过规划、执行、反思的循环，最后返回答案。
        
        返回值是 (最终答案字符串, 步骤记录列表)
        """
        # 把用户问题分解成可执行的步骤
        plan = await self.planner.decompose(question)
        
        # 这里存放每个步骤的执行记录（思考、动作、观察、结果）
        steps = []
        
        # 记录我们已经重新规划过几次了，防止无限循环
        replan_count = 0

        # 外层循环：如果某一步失败，可能会重新规划，再来一遍
        while True:
            # 按顺序执行计划中的每个步骤
            for current_step in plan:
                # 第一步：让 executor 选一个工具来完成这个任务
                tool_name, tool_input = await self.executor.decide_tool(current_step)
                
                # 记录 agent 的思考过程
                thought_msg = f"Use {tool_name} to: {current_step}"

                # 第二步：实际执行这个工具
                observation, tool_status = await self.tool_caller.run_tool(tool_name, tool_input)

                # 格式化动作记录（用于最后输出给用户看）
                action_str = f"{tool_name}({tool_input})"
                
                # 把这一步记录下来
                step_rec = StepRecord(
                    thought=thought_msg,
                    action=action_str,
                    observation=observation,
                    status=tool_status,
                )
                steps.append(step_rec)

                # 第三步：用 LLM 评估一下这一步是不是真的成功了
                # (有时候工具跑起来了但没有真正解决问题)
                step_ok = await self.reflection.judge_step(action_str, observation)
                
                # 用 LLM 的判断更新最后一步的状态
                last_rec = steps[-1]
                final_status = "success" if step_ok else "failure"
                steps[-1] = last_rec.model_copy(update={"status": final_status})

                if not step_ok:
                    # 这一步失败了，可能需要重新规划
                    replan_count += 1

                    # 超过最大尝试次数，就放弃重新规划，直接给答案
                    if replan_count > self.max_replans:
                        answer = await self.reflection.synthesize_answer(
                            question,
                            steps,
                            note="Tried multiple times but couldn't complete the task.",
                        )
                        return answer, steps

                    # 还有重新规划的机会，根据这次的失败来重新规划
                    ctx = {
                        "plan": plan,
                        "failed_step": current_step,
                        "failure_reason": observation,
                    }
                    plan = await self.planner.decompose(question, ctx)
                    # 跳出这个 for 循环，回到外层 while 重新执行新的计划
                    break
            else:
                # for 循环正常结束了，说明所有步骤都成功了
                # 现在生成最终答案
                answer = await self.reflection.synthesize_answer(question, steps)
                return answer, steps
