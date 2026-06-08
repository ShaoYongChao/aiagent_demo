"""Agent 工作流的四个主要步骤：规划、执行、工具调用、反思。

初版是用工厂函数的，后来改成类更好一些，便于管理状态。
"""

from app.llm.client import LLMClient
from app.schemas.agent import StepRecord
from app.tools.base import BaseTool

MAX_REPLANS = 2

# 这些 Prompt 是给 LLM 的指令，让 LLM 在 Agent 中扮演特定的角色
PLANNER_SYSTEM_PROMPT = (
    "You are the planning module of an AI agent. Decompose the user's question "
    "into a short ordered list of concrete, executable steps. "
    "Respond with exactly one step per line, no numbering, no bullets, "
    "no extra commentary."
)

EXECUTOR_SYSTEM_PROMPT_TEMPLATE = (
    "You are the executor module of an AI agent. Given the current task step, "
    "choose exactly one tool to use and the input to send it. "
    "Available tools: {tool_names}. "
    "Respond in exactly two lines, with no other text:\n"
    "TOOL: <tool_name>\n"
    "INPUT: <input text>"
)

REFLECTION_SYSTEM_PROMPT = (
    "You are the reflection module of an AI agent. Given a task step and the "
    "observation produced by running it, judge whether the step was completed "
    "successfully. Respond with exactly one word: SUCCESS or FAILURE."
)

FINAL_ANSWER_SYSTEM_PROMPT = (
    "You are summarizing an AI agent's work for the end user. Given the "
    "original question and the recorded steps (thought/action/observation), "
    "write a clear, concise final answer to the original question."
)


class PlannerStep:
    """把复杂的问题拆成一个个可以逐步完成的任务。"""

    def __init__(self, llm_client):
        self.llm_client = llm_client

    async def decompose(self, question, failure_context=None):
        """
        把问题转换成步骤清单。
        
        如果 failure_context 有内容，那就是在做重新规划
        (之前某个步骤失败了，现在要想办法避开这个问题)。
        """
        if failure_context:
            # 重新规划的情况：LLM 现在知道之前哪一步失败了，为什么失败
            # 让它想办法重新组织计划，避开这个坑
            prev_plan = failure_context.get("plan")
            failed_step_txt = failure_context.get("failed_step")
            reason_txt = failure_context.get("failure_reason")
            
            user_prompt = (
                f"Original question: {question}\n"
                f"Previous plan: {prev_plan}\n"
                f"Step '{failed_step_txt}' failed with: {reason_txt}\n"
                "Revise the plan so it avoids this failure and still answers the original question."
            )
        else:
            # 首次规划：直接回答"这个问题要怎么分步做"
            user_prompt = question

        # 调用 LLM 获得原始的文本响应
        raw_response = await self.llm_client.complete(PLANNER_SYSTEM_PROMPT, user_prompt)
        
        # 把 LLM 的多行响应解析成步骤清单（去掉编号、列表符号等）
        plan_list = self._parse_response(raw_response)
        
        # 如果 LLM 没有给出任何步骤，就直接用问题作为唯一的步骤
        # (有时候 LLM 可能返回空或格式不对)
        return plan_list if plan_list else [question]

    @staticmethod
    def _parse_response(raw_text):
        """从 LLM 的响应里提取步骤。"""
        # LLM 可能在每一行前面加编号或列表符号，我们需要去掉
        chars_to_strip = "-•*0123456789. \t"
        
        lines = raw_text.splitlines()
        steps = []
        
        for line in lines:
            # 先去掉前缀符号
            stripped = line.strip(chars_to_strip)
            # 如果去掉符号后还有内容，就是一个步骤
            if stripped:
                steps.append(stripped)
        
        return steps


class ExecutorStep:
    """
    看当前的任务步骤，决定用哪个工具来做。
    
    这一步的主要工作是选择合适的工具和准备输入参数。
    """

    def __init__(self, llm_client, tools):
        self.llm_client = llm_client
        self.tools = tools
        
        # 把可用工具的名字列表整理好，后面要传给 LLM
        tool_names_list = list(tools.keys())
        tool_names_str = ", ".join(tool_names_list)
        
        # 用工具列表填充 Prompt 模板
        self.system_prompt = EXECUTOR_SYSTEM_PROMPT_TEMPLATE.format(tool_names=tool_names_str)
        
        # 如果 LLM 指定的工具名不存在或格式错误，就用第一个工具作为后备
        # (虽然不太优雅，但能避免崩溃)
        self.fallback_tool = tool_names_list[0] if tool_names_list else None

    async def decide_tool(self, task_step):
        """
        为这个步骤选择工具。返回 (工具名, 工具输入)。
        """
        # 让 LLM 看当前步骤的描述，然后告诉我们应该用哪个工具
        llm_response = await self.llm_client.complete(
            self.system_prompt, 
            f"Current step: {task_step}"
        )
        
        # 从 LLM 的响应中提取工具名和输入
        tool_n, tool_inp = self._extract_tool_call(llm_response)
        
        return tool_n, tool_inp

    def _extract_tool_call(self, llm_output):
        """
        从 LLM 的输出中提取 'TOOL: xxx' 和 'INPUT: yyy'。
        
        有时候 LLM 的格式不太对，所以这里有点防御性的处理。
        """
        selected_tool = self.fallback_tool  # 如果解析失败就用这个
        selected_input = llm_output.strip()  # 默认用整个响应作为输入
        
        lines = llm_output.split("\n")
        
        for line in lines:
            line_upper = line.upper().strip()
            
            # 找 "TOOL: xxx" 这一行
            if line_upper.startswith("TOOL:"):
                # 从 "TOOL: search_tool" 中提取工具名 "search_tool"
                maybe_tool = line.split(":", 1)[1].strip()
                # 检查这个工具是否真的存在
                if maybe_tool in self.tools:
                    selected_tool = maybe_tool
            
            # 找 "INPUT: yyy" 这一行
            elif line_upper.startswith("INPUT:"):
                # 从 "INPUT: search query" 中提取输入 "search query"
                selected_input = line.split(":", 1)[1].strip()
        
        return selected_tool, selected_input


class ToolCallerStep:
    """实际运行工具的地方。"""

    def __init__(self, tools):
        self.tools = tools

    async def run_tool(self, tool_name, tool_input):
        """
        运行指定的工具。
        
        返回 (观察结果, 状态) 其中状态是 "success" 或 "failure"。
        """
        # 根据工具名找到对应的工具实例
        selected_tool = self.tools[tool_name]
        
        result_text = None
        result_status = None
        
        try:
            # 运行工具，得到结果
            result_text = await selected_tool.run(tool_input)
            result_status = "success"
        except ValueError as ve:
            # 通常是工具的输入格式不对
            result_text = f"Tool error (invalid input): {ve}"
            result_status = "failure"
        except RuntimeError as re:
            # 工具本身执行出错
            result_text = f"Tool error (runtime): {re}"
            result_status = "failure"
        except Exception as e:
            # 其他未预期的错误
            result_text = f"Tool error: {type(e).__name__}: {e}"
            result_status = "failure"
        
        return result_text, result_status


class ReflectionStep:
    """
    评估每一步的执行结果，判断是否达到了目标。
    如果没有，Agent 会考虑重新规划。
    """

    def __init__(self, llm_client):
        self.llm_client = llm_client

    async def judge_step(self, action_desc, observation_text):
        """
        判断这一步是否成功。
        
        返回 True 如果成功，False 如果失败。
        """
        # 让 LLM 看这一步做了什么、得到了什么结果
        # 然后 LLM 告诉我们这算不算完成了任务
        judgment = await self.llm_client.complete(
            REFLECTION_SYSTEM_PROMPT,
            f"Step: {action_desc}\nObservation: {observation_text}",
        )
        
        # 检查 LLM 是否说"SUCCESS"
        is_success = "SUCCESS" in judgment.upper()
        
        return is_success

    async def synthesize_answer(self, original_question, step_records, note=None):
        """
        根据所有执行过的步骤，生成一个给用户的最终答案。
        """
        # 把每一步的执行过程格式化成可读的日志
        step_log_lines = []
        for record in step_records:
            log_line = record.as_log_line()  # 格式：Thought: ... | Action: ... | Observation: ...
            step_log_lines.append(log_line)
        
        transcript = "\n".join(step_log_lines)
        
        # 准备给 LLM 的提示词
        prompt = f"Original question: {original_question}\n\nSteps taken:\n{transcript}"
        
        if note:
            # 有时候我们要传一个额外的说明（比如"已经尝试过多次仍然失败"）
            prompt += f"\n\nNote: {note}"
        
        # 让 LLM 根据所有步骤生成最终答案
        final_answer = await self.llm_client.complete(FINAL_ANSWER_SYSTEM_PROMPT, prompt)
        
        return final_answer
