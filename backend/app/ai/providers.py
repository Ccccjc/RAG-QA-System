"""
模型供应商注册表（Provider Registry）
=====================================

把「支持哪些厂商、各厂商的静态属性」收敛到一处，
避免厂商名以字符串字面量的形式散落在工厂、配置、日志各处。

本模块只放**与部署环境无关的静态元数据**：
- 厂商唯一标识 key
- 展示名
- 参考向量维度

而「会随部署变化的参数」（API Key、端点地址、模型名）
统一由 app.core.config.Settings 提供，并支持环境变量覆盖。
这样新增一家厂商只需：
  1. 在 Settings 里加 KEY / BASE_URL / MODEL / EMBEDDING_MODEL 四个配置项
  2. 在下面的 PROVIDERS 里登记一行
  3. 工厂层无需改动

关于端点
--------
智谱与阿里云百炼均已提供 OpenAI 兼容端点，因此不再需要各自的私有 SDK：
  - 智谱：https://open.bigmodel.cn/api/paas/v4
  - 百炼：https://dashscope.aliyuncs.com/compatible-mode/v1
           （国际站为 https://dashscope-intl.aliyuncs.com/compatible-mode/v1）
若走私有化部署或代理网关，用 ZHIPU_BASE_URL / QWEN_BASE_URL 覆盖即可。
"""
from __future__ import annotations

from dataclasses import dataclass

from app.core.exceptions import RAGException


@dataclass(frozen=True)
class ProviderSpec:
    """
    供应商静态元数据

    Attributes:
        key: 供应商唯一标识（配置中的 LLM_PROVIDER / EMBEDDING_PROVIDER 取值）
        display_name: 日志与提示信息中使用的可读名称
        embedding_dimension: 该 provider **默认 embedding 模型**的维度，
                             仅作为 Mock 模式占位向量的缺省值。
                             可用 ``EMBEDDING_DIMENSION`` 配置项覆盖。
                             真实调用时该值不参与——维度由模型自身决定。

                             ⚠️ 维度取决于**模型**而非 provider：同一 provider
                             换 embedding 模型，维度就可能变。因此换模型时
                             不仅要改 ``*_EMBEDDING_MODEL``，还要保证 Mock 用的
                             这个值与之一致，否则两种模式建的索引互不兼容。
    """

    key: str
    display_name: str
    embedding_dimension: int


PROVIDERS: dict[str, ProviderSpec] = {
    "zhipu": ProviderSpec(
        key="zhipu",
        display_name="智谱 GLM",
        embedding_dimension=1024,   # embedding-2 / embedding-3 默认维度
    ),
    "qwen": ProviderSpec(
        key="qwen",
        display_name="阿里云百炼·通义千问",
        embedding_dimension=1536,   # text-embedding-v2 默认维度
                                    # （注意 text-embedding-v4 是 1024，
                                    #   换模型时用 EMBEDDING_DIMENSION 覆盖）
    ),
}

SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(PROVIDERS)


class UnknownProviderException(RAGException):
    """配置了不支持的模型供应商"""

    status_code = 500
    default_code = "UNKNOWN_PROVIDER"

    def __init__(self, provider: str) -> None:
        super().__init__(
            message=(
                f"不支持的模型供应商: '{provider}'，"
                f"可选值: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        )
        self.provider = provider


def get_provider_spec(provider: str) -> ProviderSpec:
    """
    按 key 取供应商元数据

    Raises:
        UnknownProviderException: 供应商不受支持
    """
    key = (provider or "").strip().lower()
    spec = PROVIDERS.get(key)
    if spec is None:
        raise UnknownProviderException(provider)
    return spec
