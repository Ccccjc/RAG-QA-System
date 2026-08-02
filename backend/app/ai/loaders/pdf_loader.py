"""
PDF 文档加载器
"""
from typing import List
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


class PDFLoader:
    """PDF 文档加载器"""

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load(self) -> List[Document]:
        """
        加载 PDF 文档

        Returns:
            Document 列表，每个 Document 包含 page_content 和 metadata
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.file_path}")

        loader = PyPDFLoader(str(self.file_path))
        documents = loader.load()

        # 添加文件名到 metadata
        for doc in documents:
            doc.metadata["source_file"] = self.file_path.name
            doc.metadata["file_type"] = "pdf"

        return documents

    @staticmethod
    def get_page_count(file_path: str) -> int:
        """获取 PDF 页数"""
        loader = PyPDFLoader(file_path)
        return len(loader.load())
