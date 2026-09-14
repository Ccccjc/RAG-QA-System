"""
PDF 文档加载器
==============

直接使用 pypdf 读取，替代 langchain_community.document_loaders.PyPDFLoader。

改进点
------
- 不再依赖 langchain_community 这个大杂烩包
- 逐页产出 Document，metadata 带页码，供溯源定位「第几页」
- 跳过空白页，避免产生无意义的空 chunk
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


class PDFLoader:
    """PDF 文档加载器"""

    def __init__(self, file_path: str) -> None:
        self.file_path = Path(file_path)

    def load(self) -> list[Document]:
        """
        加载 PDF，每页一个 Document

        Returns:
            Document 列表，page_content 为单页文本，metadata 含 page/source_file/file_type

        Raises:
            FileNotFoundError: 文件不存在
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {self.file_path}")

        reader = PdfReader(str(self.file_path))
        documents: list[Document] = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue  # 跳过空白页（如纯图片页）
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": self.file_path.name,
                        "file_type": "pdf",
                        "page": page_number,
                    },
                )
            )

        return documents

    def get_page_count(self) -> int:
        """获取 PDF 页数（不含空白页过滤）"""
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {self.file_path}")
        return len(PdfReader(str(self.file_path)).pages)
