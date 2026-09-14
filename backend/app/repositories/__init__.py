"""
数据访问层（Repository Layer）
=============================

封装数据库的增删改查，隔离业务逻辑与 SQLAlchemy 细节。

依赖替换说明
------------
旧版 `is_deleted == False` 用了 Python 的 `==` 对 SQLAlchemy 列做比较，
会触发 FutureWarning（SQLAlchemy 2.0 要求用 `== False` 之外的显式写法，
实际推荐 `is_(False)`）。这里统一改为 `.is_(False)`。

其他查询用 select() 2.0 风格，与旧版一致。
"""
from app.repositories.chat_repo import ChatRepository
from app.repositories.document_repo import DocumentRepository
from app.repositories.user_repo import UserRepository

__all__ = ["ChatRepository", "DocumentRepository", "UserRepository"]
