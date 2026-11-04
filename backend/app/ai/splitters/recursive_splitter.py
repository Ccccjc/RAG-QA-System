"""
文本切分器（Splitter Layer）
===========================

封装 `langchain_text_splitters` 的递归字符切分。

关于 chunk_id
--------------
chunk_id = 源文件名 + 批内序号 + 内容哈希（前 12 位），见 `make_chunk_id`。

- 内容变化 → 哈希变 → ID 变，与向量一一对应
- 序号是整批 chunk 的全局下标：在文档靠前的位置插入内容，会使其后
  所有 chunk 的序号偏移，即使正文没变、ID 也会变
- 同名文件重复上传时落盘文件名会带 `_1`/`_2` 后缀，ID 同样不同

所以 chunk_id 只保证**同一批次内唯一**，不承担跨次上传的幂等去重。
重复内容的清理交给两处：检索阶段由 `ENABLE_CONTEXT_DEDUP` 按正文去重，
删除文档时按 `documents.vector_ids` 精确删除。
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
