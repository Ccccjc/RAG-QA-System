"""
递归字符文本切分器
"""
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.core.config import settings


class RecursiveTextSplitter:
    """递归字符文本切分器"""

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: List[str] = None
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.separators = separators or ["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )

    def split(self, documents: List[Document]) -> List[Document]:
        """
        切分文档

        Args:
            documents: 原始文档列表

        Returns:
            切分后的文档块列表
        """
        chunks = self.splitter.split_documents(documents)

        # 为每个 chunk 添加唯一 ID
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source_file', 'doc')}_{i}"

        return chunks

    def split_text(self, text: str) -> List[str]:
        """
        切分纯文本

        Args:
            text: 原始文本

        Returns:
            切分后的文本块列表
        """
        return self.splitter.split_text(text)
