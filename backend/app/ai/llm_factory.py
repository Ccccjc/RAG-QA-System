"""
LLM / Embedding 工厂层（Factory Layer）
=====================================

按配置装配 LLM 与 Embedding 实例，并统一「是否可用 Mock」的判定逻辑。

工厂是唯一知道「如何把配置 → 实例」的地方：
- 业务层只依赖 `BaseLLM` 协议与 `Embeddings` 接口
- 具体厂商（zhipu / qwen）由 `app.ai.providers` 注册表描述
- 新增厂商只需改注册表与 config，工厂无需改动

返回值说明
----------
- `create_llm`：返回实现 BaseLLM 协议的实例（OpenAICompatibleLLM）
- `create_embedding`：返回 CachedNormalizedEmbeddings 装饰器
  （内含归一化 + Redis 缓存），业务层无感

Embedding 命名空间必须带 provider:model：
不同模型的向量空间不同，共用命名空间会在切换模型后静默读到旧模型向量。
"""
from __future__ import annotations

from typing import Optional

from app.ai.embeddings.cached_embedding import CachedNormalizedEmbeddings
from app.ai.embeddings.openai_compatible import OpenAICompatibleEmbedding
from app.ai.llm.base import BaseLLM
from app.ai.llm.openai_compatible import OpenAICompatibleLLM
from app.ai.providers import get_provider_spec
from app.core.config import settings
from app.core.exceptions import ProviderNotConfiguredException
from app.core.logging import get_logger

logger = get_logger(__name__)


class LLMFactory:
    """LLM / Embedding 工厂"""

    @staticmethod
    def create_llm(
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        allow_mock: bool = True,
    ) -> BaseLLM:
        """
        创建 LLM 实例

        Args:
            provider: 提供商 key（zhipu/qwen），默认取 settings.LLM_PROVIDER
            api_key: 覆盖配置中的 API Key
            base_url: 覆盖配置中的端点
            model: 覆盖配置中的模型名
            temperature: 采样温度
            max_tokens: 最大 token 数
            allow_mock: 未配置 Key 时是否允许降级为 Mock。
                        生产环境可传 False，让缺配置时直接抛异常而非静默降级。
        """
        provider = (provider or settings.LLM_PROVIDER or "zhipu").strip().lower()
        spec = get_provider_spec(provider)

        resolved_key = api_key or settings.get_provider_api_key(provider)
        resolved_url = base_url or settings.get_provider_base_url(provider) or ""
        resolved_model = model or settings.get_provider_model(provider) or ""

        if not resolved_key and not allow_mock:
            raise ProviderNotConfiguredException(provider)

        return OpenAICompatibleLLM(
            api_key=resolved_key,
            base_url=resolved_url,
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @staticmethod
    def create_embedding(
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        use_cache: bool = True,
    ) -> CachedNormalizedEmbeddings:
        """
        创建 Embedding 实例（带 L2 归一化 + Redis 缓存装饰器）

        Args:
            provider: 提供商 key，默认跟随 settings.resolved_embedding_provider
            api_key: 覆盖配置中的 API Key
            base_url: 覆盖配置中的端点
            model: 覆盖配置中的 Embedding 模型名
            use_cache: 是否启用缓存装饰器。
                       关闭后仅做归一化（排查问题时有用）
        """
        provider = (provider or settings.resolved_embedding_provider).strip().lower()
        spec = get_provider_spec(provider)

        resolved_key = api_key or settings.get_provider_api_key(provider)
        resolved_url = base_url or settings.get_provider_base_url(provider) or ""
        resolved_model = (
            model or settings.get_provider_embedding_model(provider) or ""
        )

        delegate = OpenAICompatibleEmbedding(
            api_key=resolved_key,
            base_url=resolved_url,
            model=resolved_model,
            # 该维度**只用于 Mock 模式的占位向量**：真实调用时维度由模型自身
            # 决定（text-embedding-v2 = 1536，text-embedding-v4 = 1024，同一
            # provider 换模型维度就会变），而 Mock 不调外部接口、拿不到真实维度，
            # 只能用常量占位。所以要允许用 EMBEDDING_DIMENSION 覆盖 provider
            # 默认值——否则「无 Key 建的索引」与「有 Key 查的索引」维度不一致。
            dimension=settings.EMBEDDING_DIMENSION or spec.embedding_dimension,
        )

        if not use_cache:
            # 未启用缓存时也走归一化装饰器（禁用缓存，仅保留归一化语义）
            # 通过传入一个禁用的缓存实例实现，行为与「只归一化」一致
            from app.core.cache import EmbeddingCache

            no_cache = EmbeddingCache(enabled=False)
            return CachedNormalizedEmbeddings(
                delegate=delegate,
                namespace=f"{provider}:{resolved_model}",
                cache=no_cache,
            )

        return CachedNormalizedEmbeddings(
            delegate=delegate,
            namespace=f"{provider}:{resolved_model}",
        )


# --------------------------------------------------------------------------- #
# 便捷函数
# --------------------------------------------------------------------------- #

def get_llm() -> BaseLLM:
    """获取 LLM 实例（从配置装配）"""
    return LLMFactory.create_llm()


def get_embedding() -> CachedNormalizedEmbeddings:
    """获取 Embedding 实例（归一化 + 缓存）"""
    return LLMFactory.create_embedding()
