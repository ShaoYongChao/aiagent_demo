from typing import Literal, Optional, TypedDict

from pydantic import BaseModel


class StepRecord(BaseModel):
    thought: str
    action: str
    observation: str
    status: Literal["success", "failure"]

    def as_log_line(self) -> str:
        return f"Thought: {self.thought} | Action: {self.action} | Observation: {self.observation}"


class PendingCall(BaseModel):
    step: str
    thought: str
    tool_name: str
    tool_input: str


class AgentState(TypedDict):
    user_question: str
    plan: list[str]
    current_step_index: int
    steps: list[StepRecord]
    final_answer: Optional[str]
    replan_count: int
    pending_call: Optional[PendingCall]
