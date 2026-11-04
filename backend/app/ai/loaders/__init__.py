"""
文档加载器（Loader Layer）
=========================

把不同格式的文件加载为统一的 `langchain_core.documents.Document` 列表。

各格式直接调用底层库，不经过 langchain_community 的包装层：
  - PDF  → pypdf
  - Web  → httpx + beautifulsoup4

所有加载器遵循同一约定：
  - `load()` 返回 Document 列表
  - 每个 Document 的 metadata 至少含 source_file / file_type，
    供溯源与切分时注入 document_id / chunk_id
"""
from app.ai.loaders.docx_loader import DOCXLoader
from app.ai.loaders.markdown_loader import MarkdownLoader
from app.ai.loaders.pdf_loader import PDFLoader
from app.ai.loaders.txt_loader import TXTLoader
from app.ai.loaders.web_loader import WebLoader

__all__ = [
    "PDFLoader",
    "TXTLoader",
    "DOCXLoader",
    "MarkdownLoader",
    "WebLoader",
]
