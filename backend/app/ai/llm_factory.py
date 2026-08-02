"""
LLM 工厂类
根据配置自动选择使用智谱或通义千问
支持 LLM 和 Embedding 独立配置
"""
from typing import Union, Optional, Iterator, Protocol, runtime_checkable

from app.core.config import settings
from app.ai.llm.zhipu_llm import ZhipuLLM
from app.ai.llm.qwen_llm import QwenLLM
from app.ai.embeddings.zhipu_embedding import ZhipuEmbedding
from app.ai.embeddings.qwen_embedding import QwenEmbedding


@runtime_checkable
class BaseLLM(Protocol):
    """LLM 提供商的统一协议接口"""
    def invoke(self, prompt: str) -> str: ...
    async def ainvoke(self, prompt: str) -> str: ...
    def stream(self, prompt: str) -> Iterator[str]: ...


class LLMFactory:
    """LLM 工厂类"""

    @staticmethod
    def create_llm(
        provider: str = None,
        api_key: str = None,
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> Union[ZhipuLLM, QwenLLM]:
        """
        创建 LLM 实例

        Args:
            provider: 提供商 (zhipu/qwen)，默认从配置读取
            api_key: API Key，默认从配置读取
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大 token 数

        Returns:
            LLM 实例
        """
        provider = provider or settings.LLM_PROVIDER

        if provider == "qwen":
            return QwenLLM(
                api_key=api_key or settings.DASHSCOPE_API_KEY,
                model=model or settings.QWEN_MODEL,
                temperature=temperature,
                max_tokens=max_tokens
            )
        else:  # 默认使用智谱
            return ZhipuLLM(
                api_key=api_key or settings.ZHIPU_API_KEY,
                model=model or settings.ZHIPU_MODEL,
                temperature=temperature,
                max_tokens=max_tokens
            )

    @staticmethod
    def create_embedding(
        provider: str = None,
        api_key: str = None,
        model: str = None
    ) -> Union[ZhipuEmbedding, QwenEmbedding]:
        """
        创建 Embedding 实例

        Args:
            provider: 提供商 (zhipu/qwen)，默认从配置读取
                      如果未指定，则跟随 LLM_PROVIDER
            api_key: API Key，默认从配置读取
            model: 模型名称

        Returns:
            Embedding 实例
        """
        # Embedding 提供商：优先使用 EMBEDDING_PROVIDER，否则跟随 LLM_PROVIDER
        provider = provider or settings.EMBEDDING_PROVIDER or settings.LLM_PROVIDER

        if provider == "qwen":
            return QwenEmbedding(
                api_key=api_key or settings.DASHSCOPE_API_KEY,
                model=model or settings.QWEN_EMBEDDING_MODEL
            )
        else:  # 默认使用智谱
            return ZhipuEmbedding(
                api_key=api_key or settings.ZHIPU_API_KEY,
                model=model or settings.ZHIPU_EMBEDDING_MODEL
            )


# 便捷函数
def get_llm() -> Union[ZhipuLLM, QwenLLM]:
    """获取 LLM 实例"""
    return LLMFactory.create_llm()


def get_embedding() -> Union[ZhipuEmbedding, QwenEmbedding]:
    """获取 Embedding 实例"""
    return LLMFactory.create_embedding()
