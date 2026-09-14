"""
文档数据模型
============

对应 `documents` 表，记录已上传文档的落盘位置、解析状态与向量 ID。

字段与旧版保持一致（含列名），仅把声明方式从 legacy
`declarative_base()` + `Column()` 改为 SQLAlchemy 2.0 的
`DeclarativeBase` + `Mapped`/`mapped_column`。
因此既有 SQLite / MySQL 数据可直接沿用，无需迁移。

注意 `doc_metadata` 这个字段名：
SQLAlchemy 的声明式基类用 `metadata` 持有 MetaData 对象，
模型属性不能叫 `metadata`，故历史上改成 `doc_metadata`。
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import JSON, Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, SoftDeleteMixin, TimestampMixin


class Document(Base, TimestampMixin, SoftDeleteMixin):
    """文档模型"""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # 文件名取落盘后的实际名字（可能带 _1/_2 去重后缀），
    # 保证「数据库 / 磁盘 / 向量 metadata」三方一致
    filename: Mapped[str] = mapped_column(String(255), nullable=False, comment="文件名")
    file_path: Mapped[str] = mapped_column(String(512), nullable=False, comment="文件存储路径")
    file_type: Mapped[str] = mapped_column(String(50), nullable=False, comment="文件类型: pdf/txt/docx/md")
    file_size: Mapped[int] = mapped_column(Integer, default=0, comment="文件大小(字节)")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, comment="切分块数量")

    # 归属用户；鉴权关闭时为 NULL（单租户/开发模式），开启后用于数据隔离
    user_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="所属用户ID",
    )

    # Chroma 中的向量 ID 列表，删除文档时据此精确删除向量
    vector_ids: Mapped[list[str] | None] = mapped_column(
        JSON, default=list, comment="向量ID列表"
    )

    status: Mapped[str] = mapped_column(
        String(20), default="processing", comment="状态: processing/completed/failed"
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True, comment="错误信息")

    doc_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, default=dict, comment="文档元数据"
    )

    def __repr__(self) -> str:
        return (
            f"<Document(id={self.id}, filename={self.filename!r}, "
            f"status={self.status!r}, chunk_count={self.chunk_count})>"
        )
