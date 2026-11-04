"""
数据访问层（Repository Layer）
=============================

封装数据库的增删改查，隔离业务逻辑与 SQLAlchemy 细节。

查询统一用 SQLAlchemy 2.0 的 `select()` 风格；
软删除过滤用 `.is_(False)` 而不是 `== False`，避免与 Python 的等值语义混淆。
"""
from app.repositories.chat_repo import ChatRepository
from app.repositories.document_repo import DocumentRepository
from app.repositories.user_repo import UserRepository

__all__ = ["ChatRepository", "DocumentRepository", "UserRepository"]
