"""
文档加载器（Loader Layer）
=========================

把不同格式的文件加载为统一的 `langchain_core.documents.Document` 列表。

依赖替换说明
------------
旧版 PDF / Web 加载器依赖 `langchain_community.document_loaders` 的
`PyPDFLoader` / `WebBaseLoader`。langchain_community 是「大杂烩」包，
为了加载一个 PDF 要连带装进几十个无关依赖，且其中的包装层更新滞后。
这里改为直接调用底层库：
  - PDF  → pypdf（langchain 的 PyPDFLoader 本质也是包一层 pypdf）
  - Web  → httpx + beautifulsoup4（替代 WebBaseLoader 内部的 requests 链路）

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
