"""
通义千问 LLM 实现
支持 Mock 模式（无 API Key 时返回模拟回复）
"""
import asyncio
from typing import Iterator

from app.core.config import settings


class QwenLLM:
    """通义千问 LLM 实现"""

    def __init__(
        self,
        api_key: str = None,
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2048
    ):
        self.api_key = api_key or settings.DASHSCOPE_API_KEY
        self.model = model or settings.QWEN_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens

        # 检查是否有有效的 API Key
        self.use_mock = not self.api_key or self.api_key == "your_dashscope_api_key"

        if not self.use_mock:
            try:
                import dashscope
                dashscope.api_key = self.api_key
                self.dashscope = dashscope
            except Exception:
                self.use_mock = True
        else:
            self.dashscope = None

    def _mock_response(self, prompt: str) -> str:
        """生成 Mock 回复"""
        return f"""[Mock 模式 - 通义千问] 这是一个模拟回复。

由于未配置有效的通义千问 API Key，系统运行在 Mock 模式下。

您的问题是：{prompt[:100]}...

要启用完整功能，请在 backend/.env 文件中配置 DASHSCOPE_API_KEY。
您可以在此获取 API Key：https://dashscope.aliyun.com/"""

    def invoke(self, prompt: str) -> str:
        """
        同步调用 LLM

        Args:
            prompt: 输入提示

        Returns:
            生成的文本
        """
        if self.use_mock:
            return self._mock_response(prompt)

        from dashscope import Generation

        response = Generation.call(
            model=self.model,
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        if response.status_code == 200:
            return response.output.text
        else:
            raise Exception(f"通义千问调用失败: {response.code} - {response.message}")

    async def ainvoke(self, prompt: str) -> str:
        """异步调用 LLM（在线程池中运行，避免阻塞事件循环）"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.invoke, prompt)

    def stream(self, prompt: str) -> Iterator[str]:
        """
        流式调用 LLM

        Args:
            prompt: 输入提示

        Yields:
            生成的文本片段
        """
        if self.use_mock:
            response = self._mock_response(prompt)
            for char in response:
                yield char
            return

        from dashscope import Generation

        responses = Generation.call(
            model=self.model,
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True
        )

        for response in responses:
            if response.status_code == 200:
                yield response.output.text
            else:
                raise Exception(f"通义千问调用失败: {response.code} - {response.message}")

    def chat(self, messages: list) -> str:
        """
        多轮对话

        Args:
            messages: 消息列表 [{"role": "user/assistant", "content": "..."}]

        Returns:
            生成的回复
        """
        if self.use_mock:
            last_msg = messages[-1].get("content", "") if messages else ""
            return self._mock_response(last_msg)

        from dashscope import Generation

        # 通义千问使用 messages 格式
        response = Generation.call(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        if response.status_code == 200:
            return response.output.text
        else:
            raise Exception(f"通义千问调用失败: {response.code} - {response.message}")
