"""
数据库会话层（DB Layer）
=======================

集中管理异步引擎、会话工厂与建表逻辑。

旧版把引擎创建写死在 `app/api/deps.py`，`init_db.py` 又自建了第二个引擎，
两处配置稍有出入就会出现「建表用的库」和「服务跑的库」不是一个的问题。
这里收敛为单一来源，deps.py 与 init_db 脚本都从这里取。

连接池策略
----------
- SQLite（文件）：使用 NullPool。
  SQLite 的文件锁在多线程/多连接下极易触发 "database is locked"，
  且 NullPool 不接受 pool_size / max_overflow 参数
  （硬传会直接抛 TypeError），因此这里按数据库类型分支配置。
- MySQL：使用 QueuePool，并打开 pool_pre_ping 自动剔除被服务端断开的
  陈旧连接（MySQL 默认 8 小时空闲踢连接，不开 pre_ping 会偶发 500）。
"""
from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any, Optional

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None

# --------------------------------------------------------------------------- #
# 轻量「补列」迁移
#
# create_all() 只会创建**缺失的表**，不会给已存在的表补列。因此给已有库
# 新增字段（如本次的 user_id）后，老库启动时会报 "no such column"。
# 这里显式列出需要补的列，启动时对比实际结构，缺哪列补哪列（幂等）。
#
# 仅适用于「新增可空列」这类无损变更；改名/改类型/数据搬迁等复杂变更
# 仍应引入 Alembic。
# --------------------------------------------------------------------------- #
_ADDITIVE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("chat_sessions", "user_id", "INTEGER"),
    ("documents", "user_id", "INTEGER"),
)


def _sync_additive_columns(sync_conn) -> None:
    """对比实际表结构，补齐缺失的可空列（幂等）

    注：这里只补列不补索引——SQLite 与 MySQL 对「索引是否存在」的
    判断语法不一致，为保持跨库简单，迁移列暂不建索引（新建的库由
    create_all 按模型定义自动带索引）。
    """
    inspector = inspect(sync_conn)
    existing_tables = set(inspector.get_table_names())
    for table, column, ddl_type in _ADDITIVE_COLUMNS:
        if table not in existing_tables:
            continue  # 表由 create_all 新建，列已在模型定义里
        columns = {c["name"] for c in inspector.get_columns(table)}
        if column in columns:
            continue
        sync_conn.execute(
            text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")
        )
        logger.info("已为表 %s 补充列 %s", table, column)


def _engine_kwargs() -> dict[str, Any]:
    """按数据库类型组装引擎参数"""
    kwargs: dict[str, Any] = {
        "echo": settings.DB_ECHO or settings.DEBUG,
        "future": True,
    }

    if settings.DATABASE_TYPE == "sqlite":
        kwargs.update(
            {
                "poolclass": NullPool,
                # aiosqlite 在多线程间共享连接需要关闭该检查
                "connect_args": {"check_same_thread": False},
            }
        )
    else:
        kwargs.update(
            {
                "pool_size": settings.DB_POOL_SIZE,
                "max_overflow": settings.DB_MAX_OVERFLOW,
                "pool_recycle": settings.DB_POOL_RECYCLE_SECONDS,
                "pool_pre_ping": True,   # 自动重连被 MySQL 踢掉的空闲连接
            }
        )
    return kwargs


def get_engine() -> AsyncEngine:
    """获取异步引擎单例（首次调用时创建，不主动建连）"""
    global _engine
    if _engine is None:
        kwargs = _engine_kwargs()
        _engine = create_async_engine(settings.DATABASE_URL, **kwargs)
        logger.info(
            "数据库引擎已创建 type=%s echo=%s",
            settings.DATABASE_TYPE,
            kwargs.get("echo", False),
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """获取会话工厂单例"""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,   # 提交后仍可访问已加载的属性，避免异步下的惰性加载报错
            autoflush=False,
        )
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI 依赖：提供一个请求生命周期内的数据库会话

    退出时自动关闭会话；异常由调用方抛出，这里不做吞异常，
    由全局异常处理器统一转换。
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db() -> None:
    """
    建表（幂等，已存在的表不会重建）

    一次性创建所有模型对应的表：现在全部模型共用同一个 Base.metadata，
    不需要像旧版那样对三份 metadata 反复调用 create_all。
    """
    # 导入模型以触发注册；不导入的话 metadata 里没有任何表
    from app.models.base import Base  # noqa: F401  pylint: disable=import-outside-toplevel
    from app.models import chat, document, user  # noqa: F401  pylint: disable=unused-import

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # 老库补列（幂等）：create_all 不会给已存在的表加列
        await conn.run_sync(_sync_additive_columns)

    logger.info("数据库表初始化完成 type=%s", settings.DATABASE_TYPE)


async def dispose_engine() -> None:
    """释放引擎连接池（应用关闭时调用）"""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        logger.info("数据库引擎已释放")
    _engine = None
    _session_factory = None
