"""
TXT 文档加载器
"""
from typing import List
from pathlib import Path
from langchain_core.documents import Document


class TXTLoader:
    """TXT 文档加载器"""

    def __init__(self, file_path: str, encoding: str = "utf-8"):
        self.file_path = Path(file_path)
        self.encoding = encoding

    def load(self) -> List[Document]:
        """
        加载 TXT 文档

        Returns:
            Document 列表
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"TXT file not found: {self.file_path}")

        with open(self.file_path, "r", encoding=self.encoding) as f:
            content = f.read()

        document = Document(
            page_content=content,
            metadata={
                "source_file": self.file_path.name,
                "file_type": "txt"
            }
        )

        return [document]
