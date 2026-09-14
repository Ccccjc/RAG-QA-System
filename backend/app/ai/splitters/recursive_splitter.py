"""
文本切分器（Splitter Layer）
===========================

封装 `langchain_text_splitters`（1.x）的递归字符切分。

依赖替换说明
------------
旧版写了 try/except 双路径兼容：
    try:     from langchain_text_splitters import RecursiveCharacterTextSplitter
    except:  from langchain.text_splitter import ...
这是「新旧版本过渡期」的写法。现在直接依赖拆分出来的
langchain-text-splitters 1.x，`langchain.text_splitter` 这个老路径
（langchain 0.1 单体包）已彻底移除，删除那段死分支。

关于 chunk_id 的稳定性
--------------------
旧版用 `f"{source_file}_{i}"` 作为 chunk_id，仅凭文件名 + 序号，
同一文件重复上传、或文件内容变化后，chunk 与 ID 的映射会漂移，
导致「删除旧版本向量」不可靠。
这里用「源文件名 + 内容哈希」生成稳定 ID：
  - 内容不变的 chunk，其 ID 跨次上传保持不变（幂等，可去重）
  - 内容变化后 ID 随之变化，与向量一一对应
"""
from __future__ import annotations

import hashlib
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings

# 中文友好的递归分隔符：优先按段落/换行，再按中文句读，最后按字符
DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", " ", ""]


def make_chunk_id(source_file: str, index: int, text: str) -> str:
    """
    生成稳定且唯一的 chunk_id。

    用源文件名 + 全局序号 + 内容哈希，既保证同批次内唯一，
    又让「内容相同的 chunk」跨次上传保持同一 ID（便于幂等去重）。
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    safe_name = source_file.replace("/", "_").replace("\\", "_")
    return f"{safe_name}_{index}_{digest}"


class RecursiveTextSplitter:
    """递归字符文本切分器"""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[list[str]] = None,
    ) -> None:
        self.chunk_size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP
        )
        self.separators = separators or DEFAULT_SEPARATORS

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
            keep_separator=True,  # 保留分隔符，避免切分后语义断裂
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """
        切分文档列表，并为每个 chunk 注入稳定 ID。

        Args:
            documents: 原始文档列表

        Returns:
            切分后的 chunk 列表，metadata 已含 chunk_id
        """
        chunks = self._splitter.split_documents(documents)

        for i, chunk in enumerate(chunks):
            source_file = chunk.metadata.get("source_file", "doc")
            chunk.metadata["chunk_id"] = make_chunk_id(source_file, i, chunk.page_content)

        return chunks

    def split_text(self, text: str) -> list[str]:
        """切分纯文本"""
        return self._splitter.split_text(text)
