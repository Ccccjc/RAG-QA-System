"""
DOCX 文档加载器
===============

依赖 python-docx，按段落合并分块，保留自然分段结构。

改进点
------
- 段落分组从旧版硬编码 20 段，改为可配置
- 同时抽取表格文本（旧版只读 paragraphs，表格内容会丢失）
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document


class DOCXLoader:
    """DOCX 文档加载器（依赖 python-docx）"""

    def __init__(self, file_path: str, paragraphs_per_doc: int = 20) -> None:
        self.file_path = Path(file_path)
        self.paragraphs_per_doc = paragraphs_per_doc

    def load(self) -> list[Document]:
        """
        加载 DOCX，按段落分组返回

        Returns:
            Document 列表，每个 Document 对应一组段落
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"DOCX 文件不存在: {self.file_path}")

        try:
            from docx import Document as DocxDocument
        except ImportError as exc:
            raise ImportError("请安装 python-docx: pip install python-docx") from exc

        doc = DocxDocument(str(self.file_path))

        # 段落文本
        blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

        # 表格文本（按行拼接，避免表格内容丢失）
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))

        if not blocks:
            # 空文档（如纯图片 docx），仍返回一个占位文档，避免静默丢文件
            return [
                Document(
                    page_content="",
                    metadata={
                        "source_file": self.file_path.name,
                        "file_type": "docx",
                        "page": 1,
                    },
                )
            ]

        documents: list[Document] = []
        step = max(1, self.paragraphs_per_doc)
        for i in range(0, len(blocks), step):
            chunk = blocks[i : i + step]
            documents.append(
                Document(
                    page_content="\n".join(chunk),
                    metadata={
                        "source_file": self.file_path.name,
                        "file_type": "docx",
                        "page": i // step + 1,
                    },
                )
            )

        return documents
