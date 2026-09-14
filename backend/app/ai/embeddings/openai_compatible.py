"""
基于官方 OpenAI SDK 的统一 Embedding 实现
========================================

与 LLM 层同理，智谱与百炼的 Embedding 都走 OpenAI 兼容端点，
这里用 `openai` SDK 统一调用，替换旧的 `zhipuai` / `dashscope` 私有实现。

实现 `langchain_core.embeddings.Embeddings` 接口，
这样既能直接被 `langchain-chroma` 的 Chroma 接受，
也保持与旧版 `CachedNormalizedEmbeddings` 装饰器的兼容。

关键改进
--------
1. **异步向量化用原生 AsyncOpenAI**，不再线程池伪装
2. **批量分片**：百炼/智谱的单次批量上限有限（通常 10 条），
   超过 `EMBEDDING_BATCH_SIZE` 的输入自动切批，避免「一次性传 500 个
   chunk 直接被上游拒掉」的老问题
3. **重试**：指数退避，抖动自动重试
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections import Counter
from typing import Optional

from langchain_core.embeddings import Embeddings
from openai import AsyncOpenAI, OpenAI

from app.core.config import settings
from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.utils.retry import build_async_retryer, build_sync_retryer

logger = get_logger(__name__)


def _record_embedding_call(duration: float, documents: int, ok: bool) -> None:
    """记录一次真实向量化调用（Mock 模式不计入）"""
    metrics = get_metrics()
    metrics.incr("embedding_calls_total")
    metrics.incr("embedding_documents_total", documents)
    if not ok:
        metrics.incr("embedding_calls_failed_total")
    metrics.observe("embedding_latency_seconds", duration)


# --------------------------------------------------------------------------- #
# Mock Embedding：词法重叠的玩具实现
#
# 无 Key / 演示环境需要一个**确定性且可比较**的占位向量：
#   1. 确定性  —— 同一文本跨进程必须得到同一向量，否则「本次入库的向量、
#      下次查询对不上」。（不能用内置 hash()：它对 str 加了随机盐。）
#   2. 可比较  —— 语义相近的文本相似度要更高，否则检索恒为空，
#      整条 RAG 链路在演示时看起来是坏的。
#
# 做法是经典的 hashing trick（哈希技巧）+ **带符号桶**：
#   1. 切 token：CJK 取单字与相邻二元组，拉丁/数字按词
#   2. 每个 token 用 blake2b 稳定哈希到某一维，符号由额外的位决定
#   3. 次线性词频加权，最后 L2 归一化
#
# 带符号是必要的：无符号时，不同 token 撞进同一桶会**累加**，制造虚假相似度；
# 带符号后碰撞在期望上相互抵消。
#
# ⚠️ 这是**词法重叠**，不是语义相似度：它的余弦量纲远低于真实 Embedding
# （典型 0.2~0.5 vs 0.7~0.9）。因此 Mock 模式下需要相应调低
# MIN_SIMILARITY_THRESHOLD，否则相关片段会被阈值全部过滤掉。
# --------------------------------------------------------------------------- #
# CJK 统一表意文字区间 U+4E00–U+9FFF
_CJK_RE = re.compile(r"[一-鿿]")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """切出检索用的 token：拉丁/数字按词，CJK 取单字与相邻二元组"""
    lowered = text.lower()
    tokens = _WORD_RE.findall(lowered)

    cjk_chars = _CJK_RE.findall(lowered)
    tokens.extend(cjk_chars)
    tokens.extend(a + b for a, b in zip(cjk_chars, cjk_chars[1:]))
    return tokens


class OpenAICompatibleEmbedding(Embeddings):
    """
    基于 OpenAI 兼容协议的 Embedding 实现

    Args:
        api_key: 提供商 API Key
        base_url: OpenAI 兼容端点
        model: Embedding 模型名
        dimension: 向量维度（Mock 模式占位向量用；真实调用时不传该参数，
                   由模型自身决定维度）
        mock: 是否强制 Mock 模式（默认按 Key 是否有效自动判定）
    """

    def __init__(
        self,
        *,
        api_key: Optional[str],
        base_url: str,
        model: str,
        dimension: int = 1024,
        mock: Optional[bool] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.dimension = dimension
        self.use_mock = (
            mock
            if mock is not None
            else not self._is_valid_key(api_key)
        )

        self._client: Optional[OpenAI] = None
        self._async_client: Optional[AsyncOpenAI] = None

        if self.use_mock:
            logger.warning(
                "Embedding 未配置有效 API Key，进入 Mock 模式（model=%s）", model
            )

    @staticmethod
    def _is_valid_key(api_key: Optional[str]) -> bool:
        if not api_key:
            return False
        return api_key.strip().lower() not in {
            "your_api_key",
            "your_api_key_here",
            "your_zhipu_api_key_here",
            "your_dashscope_api_key",
            "your_dashscope_api_key_here",
            "change_me",
            "sk-xxx",
        }

    # ------------------------------------------------------------------ #
    # 客户端
    # ------------------------------------------------------------------ #
    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
                max_retries=0,
            )
        return self._client

    def _get_async_client(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
                max_retries=0,
            )
        return self._async_client

    # ------------------------------------------------------------------ #
    # Mock
    # ------------------------------------------------------------------ #
    def _mock_embedding(self, text: str) -> list[float]:
        """
        基于词法重叠生成确定性占位向量（算法与取舍见模块头部说明）

        旧实现（crc32 做种子 + 伪随机）虽然确定性，但任意两段文本的向量
        **近似正交**，语义相近也不例外——检索永远召回不到东西，
        无 Key 时整条链路看起来是坏的。改为对 token 做带符号哈希后，
        共享词越多余弦越高，演示场景下检索能真正命中。
        """
        # 空文本/纯符号文本给一个固定的非零向量，避免零向量破坏余弦计算
        counts = Counter(_tokenize(text)) or Counter({"\x00": 1})

        vector = [0.0] * self.dimension
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimension
            # 最高位决定符号：碰撞时相互抵消，而不是一律累加出虚假相似度
            sign = 1.0 if value & (1 << 63) else -1.0
            # 次线性词频：避免重复词把方向完全带偏
            vector[index] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]

    # ------------------------------------------------------------------ #
    # 真实调用
    # ------------------------------------------------------------------ #
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """同步批量向量化（已分片，且带重试）"""
        if not texts:
            return []

        def _call(slice_: list[str]) -> list[list[float]]:
            response = self._get_client().embeddings.create(
                model=self.model,
                input=slice_,
            )
            # 按 index 排序，防止上游返回顺序与输入不一致
            data = sorted(response.data, key=lambda d: d.index)
            return [item.embedding for item in data]

        retryer = build_sync_retryer(
            logger,
            max_attempts=settings.EMBEDDING_MAX_RETRIES,
            min_seconds=settings.EMBEDDING_RETRY_MIN_SECONDS,
            max_seconds=settings.EMBEDDING_RETRY_MAX_SECONDS,
        )

        batch_size = max(1, settings.EMBEDDING_BATCH_SIZE)
        started = time.perf_counter()
        ok = False
        try:
            out: list[list[float]] = []
            for start in range(0, len(texts), batch_size):
                out.extend(retryer(_call, texts[start : start + batch_size]))
            ok = True
            return out
        finally:
            _record_embedding_call(time.perf_counter() - started, len(texts), ok)

    async def _aembed_batch(self, texts: list[str]) -> list[list[float]]:
        """异步批量向量化（已分片，且带重试）"""
        if not texts:
            return []

        async def _call(slice_: list[str]) -> list[list[float]]:
            response = await self._get_async_client().embeddings.create(
                model=self.model,
                input=slice_,
            )
            data = sorted(response.data, key=lambda d: d.index)
            return [item.embedding for item in data]

        retryer = build_async_retryer(
            logger,
            max_attempts=settings.EMBEDDING_MAX_RETRIES,
            min_seconds=settings.EMBEDDING_RETRY_MIN_SECONDS,
            max_seconds=settings.EMBEDDING_RETRY_MAX_SECONDS,
        )

        batch_size = max(1, settings.EMBEDDING_BATCH_SIZE)
        started = time.perf_counter()
        ok = False
        try:
            out: list[list[float]] = []
            for start in range(0, len(texts), batch_size):
                out.extend(await retryer(_call, texts[start : start + batch_size]))
            ok = True
            return out
        finally:
            _record_embedding_call(time.perf_counter() - started, len(texts), ok)

    # ------------------------------------------------------------------ #
    # langchain Embeddings 接口
    # ------------------------------------------------------------------ #
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量向量化（文档入库路径）"""
        if self.use_mock:
            return [self._mock_embedding(t) for t in texts]
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        """单条查询向量化"""
        if self.use_mock:
            return self._mock_embedding(text)
        result = self._embed_batch([text])
        return result[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """异步批量向量化"""
        if self.use_mock:
            return [self._mock_embedding(t) for t in texts]
        return await self._aembed_batch(texts)

    async def aembed_query(self, text: str) -> list[float]:
        """异步单条向量化"""
        if self.use_mock:
            return self._mock_embedding(text)
        result = await self._aembed_batch([text])
        return result[0]
