"""
TXT 文档加载器
==============

纯文本加载。改进点：自动识别编码，避免非 UTF-8 的 txt 直接抛
UnicodeDecodeError（旧代码硬编码 utf-8，遇到 GBK 文件就失败）。
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

# 常见中文编码，按优先级依次尝试
_FALLBACK_ENCODINGS = ("utf-8", "gbk", "gb18030", "utf-16", "latin-1")


class TXTLoader:
    """TXT 文档加载器"""

    def __init__(self, file_path: str, encoding: str | None = None) -> None:
        self.file_path = Path(file_path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        """
        加载 TXT 文档

        Returns:
            单个 Document（整篇作为一个文档，后续由切分器切分）
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"TXT 文件不存在: {self.file_path}")

        content = self._read_with_encoding()

        return [
            Document(
                page_content=content,
                metadata={
                    "source_file": self.file_path.name,
                    "file_type": "txt",
                },
            )
        ]

    def _read_with_encoding(self) -> str:
        """按指定编码读取，失败则自动回退常见中文编码"""
        if self.encoding:
            encodings = (self.encoding,)
        else:
            encodings = _FALLBACK_ENCODINGS

        last_error: Exception | None = None
        for enc in encodings:
            try:
                with open(self.file_path, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError as exc:
                last_error = exc
                continue

        # 所有编码都失败
        raise ValueError(
            f"无法识别 TXT 文件编码: {self.file_path}（{last_error}）"
        )
