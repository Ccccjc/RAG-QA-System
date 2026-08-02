"""
数据访问层模块
"""
from app.repositories.document_repo import DocumentRepository
from app.repositories.chat_repo import ChatRepository

__all__ = ["DocumentRepository", "ChatRepository"]
