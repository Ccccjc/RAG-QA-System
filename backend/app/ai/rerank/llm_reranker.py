"""
基于 LLM 的重排器（LLM Reranker）
================================

把「query + 候选片段」一次性交给模型，让它输出相关性排序。

为什么用「一次批量排序」而不是「逐条打分」
--------------------------------------
逐条打分要对 N 个片段发 N 次请求，延迟与成本都是线性的；
一次让模型输出完整排序只需一次调用，且模型在同一上下文里横向比较，
排序的一致性好于各自独立打分。

鲁棒性
------
模型输出是不可信的：可能带解释文字、漏编号、给越界编号。
``_parse_ranking`` 对此逐一兜底——坏编号跳过、漏掉的编号按原顺序补在末尾，
保证「重排最差不优于原顺序」，绝不会因为模型输出异常而丢失检索结果。
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from app.ai.llm.base import BaseLLM
from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.document import DocumentChunk

logger = get_logger(__name__)

_RERANK_PROMPT = """\
你是一个检索结果重排器。请根据用户问题，把下列候选片段按相关性从高到低排序。

用户问题：
{question}

候选片段：
{candidates}

只返回 JSON，不要有其他内容：
{{"ranking": [编号1, 编号2, ...]}}

要求：
1. 编号即上面方括号中的数字，从 1 开始
2. 必须完整包含全部 {count} 个编号，不重复、不遗漏
3. 与问题无关的片段排在最后
"""


class LLMReranker:
    """用 LLM 对候选片段重排（只改顺序、不改分数）"""

    def __init__(
        self,
        llm: BaseLLM,
        candidates: Optional[int] = None,
        doc_chars: Optional[int] = None,
    ) -> None:
        self.llm = llm
        self.candidates = candidates if candidates is not None else settings.RERANK_CANDIDATES
        self.doc_chars = doc_chars if doc_chars is not None else settings.RERANK_DOC_CHARS

    @property
    def is_active(self) -> bool:
        return True

    async def rerank(
        self, query: str, chunks: list[DocumentChunk]
    ) -> list[DocumentChunk]:
        # 单条结果无需重排；同时避免为一条片段白花一次模型调用
        if len(chunks) <= 1:
            return chunks

        # 只把前 candidates 条送进 Prompt（控制成本），其余原序接在后面
        pool = chunks[: self.candidates]
        prompt = self._build_prompt(query, pool)

        try:
            raw = await self.llm.ainvoke(prompt)
            order = self._parse_ranking(raw, len(pool))
        except Exception as exc:  # noqa: BLE001 - 重排失败必须降级而非中断
            logger.warning("重排失败，保持向量检索原顺序: %s", exc)
            return chunks

        reranked = [pool[i] for i in order]
        reranked.extend(chunks[len(pool):])
        logger.debug("重排完成: %d 条候选", len(pool))
        return reranked

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _build_prompt(self, query: str, chunks: list[DocumentChunk]) -> str:
        lines = []
        for i, chunk in enumerate(chunks, 1):
            snippet = " ".join(chunk.content[: self.doc_chars].split())
            lines.append(f"[{i}] ({chunk.document_name}) {snippet}")
        return _RERANK_PROMPT.format(
            question=query,
            candidates="\n".join(lines),
            count=len(chunks),
        )

    @staticmethod
    def _parse_ranking(raw: str, n: int) -> list[int]:
        """
        解析模型返回的排序，返回 0-based 下标列表

        任何异常编号都被跳过，遗漏的编号按原顺序补在末尾，
        因此结果始终是 ``range(n)`` 的一个排列——不重不漏。
        """
        # 模型可能返回 {"ranking": [...]}，也可能直接返回 [ ... ]
        data: Any = None
        for pattern in (r"\{.*\}", r"\[.*\]"):
            match = re.search(pattern, raw, re.DOTALL)
            if not match:
                continue
            try:
                data = json.loads(match.group())
                break
            except json.JSONDecodeError:
                continue

        if data is None:
            raise ValueError(f"未找到可解析的 JSON: {raw[:200]}")

        # 容错：模型有时直接返回数组而不是 {"ranking": [...]}
        raw_ranking = data if isinstance(data, list) else (
            data.get("ranking") or data.get("order") or []
        )

        ordered: list[int] = []
        seen: set[int] = set()
        for item in raw_ranking:
            try:
                index = int(item) - 1        # 编号从 1 开始
            except (TypeError, ValueError):
                continue
            if 0 <= index < n and index not in seen:
                seen.add(index)
                ordered.append(index)

        ordered.extend(i for i in range(n) if i not in seen)
        return ordered
