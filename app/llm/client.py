"""包装 OpenAI API 的简单客户端。

配置来自环境变量（见 app.config.settings）。
"""

from openai import AsyncOpenAI

from app.config.settings import get_settings


class LLMClient:
    """对 OpenAI 兼容 API 的简单异步包装。"""

    def __init__(self, client=None, model=None):
        settings = get_settings()
        
        # 如果没传 client（通常是测试时会传），就创建一个真实的
        if client is None:
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
            )
        else:
            # 测试时注入 fake client
            self._client = client
        
        # 用哪个模型，默认从配置读
        self._model = model or settings.model_name

    async def complete(self, system_prompt, user_prompt):
        """
        调用 LLM 完成一个对话轮次。
        
        返回 LLM 的响应文本。
        """
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        
        # 提取响应内容
        content = response.choices[0].message.content
        
        # 有时候 LLM 可能返回 None，这时候就返回空字符串
        return content if content else ""
