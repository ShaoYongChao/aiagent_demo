class FakeLLMClient:
    """Test double for LLMClient. Returns queued responses in order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._responses.pop(0)
