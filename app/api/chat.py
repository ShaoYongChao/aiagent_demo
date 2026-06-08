from fastapi import APIRouter, Request

from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter()

# 目前 MVP 阶段没有真正的会话管理，所以所有用户的对话都用同一个隐式会话 ID
# 等以后要支持多用户时，再在 ChatRequest 里加 session_id 字段
DEFAULT_SESSION_ID = "default"


@router.post("/chat")
async def chat(payload: ChatRequest, request: Request):
    """处理用户提问，运行 Agent，返回答案和执行步骤。"""
    agent = request.app.state.agent
    short_term_memory = request.app.state.short_term_memory

    # 先把用户的问题存到数据库（这样以后可以查回放历史）
    await short_term_memory.save(payload.message, metadata={"role": "user"})

    # 运行 Agent 处理问题
    answer, steps = await agent.run(payload.message)

    # 把 Agent 的答案也存起来
    await short_term_memory.save(answer, metadata={"role": "assistant"})

    # 把每一步的执行过程转成文本格式，供客户端显示
    step_logs = [step.as_log_line() for step in steps]
    
    return ChatResponse(answer=answer, steps=step_logs)
