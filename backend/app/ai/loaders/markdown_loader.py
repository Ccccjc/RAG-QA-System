"""
Markdown 文档加载器
"""
import re
from typing import List
from pathlib import Path
from langchain_core.documents import Document


class MarkdownLoader:
    """Markdown 文档加载器，按标题层级切分为独立 Document"""

    def __init__(self, file_path: str, encoding: str = "utf-8"):
        self.file_path = Path(file_path)
        self.encoding = encoding

    def load(self) -> List[Document]:
        """
        加载 Markdown 文档，按一级/二级标题切分段落

        Returns:
            Document 列表，每个标题区块为一个 Document
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Markdown file not found: {self.file_path}")

        with open(self.file_path, "r", encoding=self.encoding) as f:
            content = f.read()

        sections = self._split_by_headers(content)
        documents = []
        for idx, (title, body) in enumerate(sections):
            text = f"{title}\n{body}".strip() if title else body.strip()
            if not text:
                continue
            documents.append(Document(
                page_content=text,
                metadata={
                    "source_file": self.file_path.name,
                    "file_type": "md",
                    "page": idx + 1,
                    "section_title": title.strip("# ").strip(),
                }
            ))
        return documents

    @staticmethod
    def _split_by_headers(content: str) -> List[tuple]:
        """按 # / ## 标题切分，返回 (header_line, body) 列表"""
        pattern = re.compile(r"^(#{1,2} .+)$", re.MULTILINE)
        matches = list(pattern.finditer(content))

        if not matches:
            return [("", content)]

        sections = []
        for i, match in enumerate(matches):
            header = match.group(0)
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            sections.append((header, content[start:end]))

        # 标题前的内容（前言）
        if matches[0].start() > 0:
            sections.insert(0, ("", content[:matches[0].start()]))

        return sections
