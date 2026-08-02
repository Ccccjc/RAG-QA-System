"""
数据库初始化脚本
"""
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from app.core.config import settings
from app.models.document import Base as DocumentBase
from app.models.chat import Base as ChatBase
from app.models.user import Base as UserBase


async def init_db():
    """初始化数据库表"""
    engine = create_async_engine(settings.DATABASE_URL, echo=True)

    async with engine.begin() as conn:
        # 创建所有表
        await conn.run_sync(DocumentBase.metadata.create_all)
        await conn.run_sync(ChatBase.metadata.create_all)
        await conn.run_sync(UserBase.metadata.create_all)

    print("[OK] Database tables created successfully")


if __name__ == "__main__":
    asyncio.run(init_db())
