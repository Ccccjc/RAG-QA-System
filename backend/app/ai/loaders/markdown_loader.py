"""
Markdown 文档加载器
===================

按标题层级切分为独立 Document，保留文档的结构语义，
让「检索到的片段能知道它属于哪个章节」。
"""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document

_HEADER_RE = re.compile(r"^(#{1,3} .+)$", re.MULTILINE)


class MarkdownLoader:
    """Markdown 文档加载器，按标题层级切分为独立 Document"""

    def __init__(self, file_path: str, encoding: str = "utf-8") -> None:
        self.file_path = Path(file_path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        """
        加载 Markdown，按 # / ## / ### 标题切分段落

        Returns:
            Document 列表，每个标题区块为一个 Document
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Markdown 文件不存在: {self.file_path}")

        with open(self.file_path, "r", encoding=self.encoding) as f:
            content = f.read()

        sections = self._split_by_headers(content)
        documents: list[Document] = []
        for idx, (title, body) in enumerate(sections):
            text = f"{title}\n{body}".strip() if title else body.strip()
            if not text:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": self.file_path.name,
                        "file_type": "md",
                        "page": idx + 1,
                        "section_title": title.lstrip("# ").strip() if title else "",
                    },
                )
            )
        return documents

    @staticmethod
    def _split_by_headers(content: str) -> list[tuple[str, str]]:
        """按标题切分，返回 (header_line, body) 列表"""
        matches = list(_HEADER_RE.finditer(content))

        if not matches:
            return [("", content)]

        sections: list[tuple[str, str]] = []
        for i, match in enumerate(matches):
            header = match.group(0)
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            sections.append((header, content[start:end]))

        # 第一个标题之前的内容（前言）
        if matches[0].start() > 0:
            sections.insert(0, ("", content[: matches[0].start()]))

        return sections
