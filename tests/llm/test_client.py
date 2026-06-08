import pytest

from app.llm.client import LLMClient


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content):
        self._content = content
        self.last_kwargs = None

    async def create(self, **kwargs):
        self.last_kwargs = kwargs
        return _FakeResponse(self._content)


class _FakeChat:
    def __init__(self, content):
        self.completions = _FakeCompletions(content)


class _FakeAsyncOpenAI:
    def __init__(self, content):
        self.chat = _FakeChat(content)


@pytest.mark.asyncio
async def test_llm_client_returns_message_content_and_uses_model():
    fake = _FakeAsyncOpenAI("hello world")
    client = LLMClient(client=fake, model="test-model")

    result = await client.complete("system prompt", "user prompt")

    assert result == "hello world"
    sent = fake.chat.completions.last_kwargs
    assert sent["model"] == "test-model"
    assert sent["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]


@pytest.mark.asyncio
async def test_llm_client_returns_empty_string_for_missing_content():
    fake = _FakeAsyncOpenAI(None)
    client = LLMClient(client=fake, model="test-model")

    result = await client.complete("system", "user")

    assert result == ""
