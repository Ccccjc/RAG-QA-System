"""
文档数据访问层
==============

封装 documents 表的 CRUD。
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document


class DocumentRepository:
    """文档数据访问层

    所有查询都接受 ``user_id``：传具体值即按用户隔离（鉴权开启时），
    传 None 表示不过滤（鉴权关闭/单租户开发模式）。
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    @staticmethod
    def _owner_conditions(user_id: Optional[int]) -> list:
        """归属过滤条件：user_id 为 None 时不加限制"""
        if user_id is None:
            return []
        return [Document.user_id == user_id]

    async def save(self, document: Document) -> Document:
        """保存文档"""
        self.db.add(document)
        await self.db.commit()
        await self.db.refresh(document)
        return document

    async def get_by_id(
        self, doc_id: int, user_id: Optional[int] = None
    ) -> Optional[Document]:
        """根据 ID 获取文档（排除已软删除，可按用户收窄）"""
        result = await self.db.execute(
            select(Document).where(
                Document.id == doc_id,
                Document.is_deleted.is_(False),
                *self._owner_conditions(user_id),
            )
        )
        return result.scalar_one_or_none()

    async def get_all(
        self, skip: int = 0, limit: int = 100, user_id: Optional[int] = None
    ) -> list[Document]:
        """分页获取文档列表（按创建时间倒序，可按用户收窄）"""
        result = await self.db.execute(
            select(Document)
            .where(
                Document.is_deleted.is_(False),
                *self._owner_conditions(user_id),
            )
            .order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def count(self, user_id: Optional[int] = None) -> int:
        """获取未删除文档总数（用 COUNT 而非全量拉取，可按用户收窄）"""
        result = await self.db.execute(
            select(func.count())
            .select_from(Document)
            .where(
                Document.is_deleted.is_(False),
                *self._owner_conditions(user_id),
            )
        )
        return int(result.scalar_one())

    async def update_status(
        self, document: Document, status: str, error_message: Optional[str] = None
    ) -> None:
        """更新文档状态（含错误信息）

        注意：这里采用 ORM 属性赋值而非 Core 层 update() 语句。
        Core update() 默认 synchronize_session="auto"，遇 JSON 等复杂列
        会回退到 fetch 策略并把 session 内对象的对应属性置为过期，
        之后在请求上下文外访问这些属性会触发 MissingGreenlet 异步错误。
        """
        document.status = status
        if error_message:
            document.error_message = error_message
        self.db.add(document)
        await self.db.commit()

    async def update_vector_ids(
        self,
        document: Document,
        vector_ids: list[str],
        chunk_count: int = 0,
        file_size: int = 0,
    ) -> None:
        """更新向量 ID 列表、切分块数与文件大小，并将状态置为 completed

        同样使用 ORM 属性赋值：对象与数据库状态天然一致，
        且不受 synchronize_session 策略影响（原因见 update_status）。
        """
        document.vector_ids = list(vector_ids)
        document.chunk_count = chunk_count
        document.file_size = file_size
        document.status = "completed"
        self.db.add(document)
        await self.db.commit()

    async def delete(self, doc_id: int, user_id: Optional[int] = None) -> bool:
        """软删除文档（可按用户收窄，避免越权删除他人文档）"""
        result = await self.db.execute(
            update(Document)
            .where(Document.id == doc_id, *self._owner_conditions(user_id))
            .values(is_deleted=True)
        )
        await self.db.commit()
        return result.rowcount > 0

    async def get_by_ids(self, doc_ids: list[int]) -> list[Document]:
        """根据 ID 列表批量获取文档"""
        result = await self.db.execute(
            select(Document).where(
                Document.id.in_(doc_ids),
                Document.is_deleted.is_(False),
            )
        )
        return list(result.scalars().all())
