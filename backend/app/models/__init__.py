"""
数据模型层（Model Layer）

所有模型共用 app.models.base.Base，一次 create_all 建全表。

导入本包即完成所有模型的注册，建表前请确保已导入：
    from app.models import Base
"""
from app.models.base import Base, SoftDeleteMixin, TimestampMixin, utc_now
from app.models.chat import ChatMessage, ChatSession, MessageRole
from app.models.document import Document
from app.models.user import User

__all__ = [
    "Base",
    "TimestampMixin",
    "SoftDeleteMixin",
    "utc_now",
    "Document",
    "ChatSession",
    "ChatMessage",
    "MessageRole",
    "User",
]
