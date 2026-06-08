import pytest
from pydantic import ValidationError

from app.schemas.chat import ChatRequest, ChatResponse


def test_chat_request_requires_message():
    with pytest.raises(ValidationError):
        ChatRequest()


def test_chat_request_accepts_message():
    request = ChatRequest(message="hello")
    assert request.message == "hello"


def test_chat_response_shape():
    response = ChatResponse(answer="hi", steps=["s1", "s2"])
    assert response.model_dump() == {"answer": "hi", "steps": ["s1", "s2"]}
