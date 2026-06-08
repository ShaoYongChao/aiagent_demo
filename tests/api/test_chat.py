import httpx
import pytest

from app.agents.agent import Agent
from app.main import create_app
from app.schemas.agent import StepRecord


class _FakeShortTermMemory:
    def __init__(self):
        self.saved: list[tuple[str, dict | None]] = []

    async def save(self, content, metadata=None):
        self.saved.append((content, metadata))

    async def retrieve(self, limit=10):
        return []

    async def search(self, query, top_k=5):
        return []


class _FakeAgent:
    """用来替换 Agent 的 Fake 实现，用于测试 API 层。"""

    def __init__(self, answer, steps):
        self._answer = answer
        self._steps = steps
        self.run_called_with = None

    async def run(self, question):
        self.run_called_with = question
        return self._answer, self._steps


@pytest.mark.asyncio
async def test_chat_endpoint_returns_answer_and_step_log_lines():
    app = create_app()
    app.state.agent = _FakeAgent(
        "42",
        [StepRecord(thought="t", action="a", observation="o", status="success")],
    )
    app.state.short_term_memory = _FakeShortTermMemory()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/chat", json={"message": "What is the answer?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "42",
        "steps": ["Thought: t | Action: a | Observation: o"],
    }


@pytest.mark.asyncio
async def test_chat_endpoint_calls_agent_run_with_message():
    app = create_app()
    fake_agent = _FakeAgent("ok", [])
    app.state.agent = fake_agent
    app.state.short_term_memory = _FakeShortTermMemory()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post("/api/chat", json={"message": "hello agent"})

    assert fake_agent.run_called_with == "hello agent"


@pytest.mark.asyncio
async def test_chat_endpoint_saves_user_and_assistant_turns_to_short_term_memory():
    app = create_app()
    app.state.agent = _FakeAgent(
        "42",
        [StepRecord(thought="t", action="a", observation="o", status="success")],
    )
    fake_memory = _FakeShortTermMemory()
    app.state.short_term_memory = fake_memory

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/chat", json={"message": "What is the answer?"})

    assert response.status_code == 200
    assert fake_memory.saved == [
        ("What is the answer?", {"role": "user"}),
        ("42", {"role": "assistant"}),
    ]


@pytest.mark.asyncio
async def test_chat_endpoint_rejects_missing_message():
    app = create_app()
    app.state.agent = _FakeAgent("", [])
    app.state.short_term_memory = _FakeShortTermMemory()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/chat", json={})

    assert response.status_code == 422

