"""
DOCX 文档加载器
"""
from typing import List
from pathlib import Path
from langchain_core.documents import Document


class DOCXLoader:
    """DOCX 文档加载器（依赖 python-docx）"""

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load(self) -> List[Document]:
        """
        加载 DOCX 文档，按段落分页返回

        Returns:
            Document 列表，每个 Document 对应一个段落块
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"DOCX file not found: {self.file_path}")

        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")

        doc = DocxDocument(str(self.file_path))

        # 按段落合并，每 20 段作为一个 Document，保留自然分段结构
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

        chunk_size = 20
        documents = []
        for i in range(0, len(paragraphs), chunk_size):
            chunk_paragraphs = paragraphs[i:i + chunk_size]
            content = "\n".join(chunk_paragraphs)
            documents.append(Document(
                page_content=content,
                metadata={
                    "source_file": self.file_path.name,
                    "file_type": "docx",
                    "page": i // chunk_size + 1,
                }
            ))

        return documents
