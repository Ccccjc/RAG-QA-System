"""
文档加载器模块
"""
from app.ai.loaders.pdf_loader import PDFLoader
from app.ai.loaders.txt_loader import TXTLoader
from app.ai.loaders.web_loader import WebLoader

__all__ = ["PDFLoader", "TXTLoader", "WebLoader"]
