"""
文档数据访问层
"""
from typing import List, Optional
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document


class DocumentRepository:
    """文档数据访问层"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def save(self, document: Document) -> Document:
        """保存文档"""
        self.db.add(document)
        await self.db.commit()
        await self.db.refresh(document)
        return document

    async def get_by_id(self, doc_id: int) -> Optional[Document]:
        """根据 ID 获取文档"""
        result = await self.db.execute(
            select(Document).where(
                Document.id == doc_id,
                Document.is_deleted == False
            )
        )
        return result.scalar_one_or_none()

    async def get_all(self, skip: int = 0, limit: int = 100) -> List[Document]:
        """获取所有文档"""
        result = await self.db.execute(
            select(Document)
            .where(Document.is_deleted == False)
            .order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return result.scalars().all()

    async def count(self) -> int:
        """获取文档总数"""
        result = await self.db.execute(
            select(Document).where(Document.is_deleted == False)
        )
        return len(result.scalars().all())

    async def update_status(self, doc_id: int, status: str, error_message: str = None) -> None:
        """更新文档状态"""
        update_data = {"status": status}
        if error_message:
            update_data["error_message"] = error_message

        await self.db.execute(
            update(Document)
            .where(Document.id == doc_id)
            .values(**update_data)
        )
        await self.db.commit()

    async def update_vector_ids(self, doc_id: int, vector_ids: List[str]) -> None:
        """更新向量 ID 列表"""
        await self.db.execute(
            update(Document)
            .where(Document.id == doc_id)
            .values(vector_ids=vector_ids, status="completed")
        )
        await self.db.commit()

    async def delete(self, doc_id: int) -> bool:
        """软删除文档"""
        result = await self.db.execute(
            update(Document)
            .where(Document.id == doc_id)
            .values(is_deleted=True)
        )
        await self.db.commit()
        return result.rowcount > 0

    async def get_by_ids(self, doc_ids: List[int]) -> List[Document]:
        """根据 ID 列表获取文档"""
        result = await self.db.execute(
            select(Document)
            .where(Document.id.in_(doc_ids), Document.is_deleted == False)
        )
        return result.scalars().all()
