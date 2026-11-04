"""
数据模型基类
============

统一 SQLAlchemy 声明式基类与公共字段 Mixin。

为什么是单一 Base
------------------
全项目共用一份 MetaData，一次 `Base.metadata.create_all()` 就能建全部表，
跨模型的 `relationship()` 与外键也能被统一解析。
若按模型各建一个 `declarative_base()`，就会出现多份互不相识的 MetaData：
建表要逐份调用 `create_all()`（漏一份不会报错，只是少建一张表），
外键与关系也无法跨模型解析。

模型字段统一用 `Mapped` / `mapped_column` 注解，便于 IDE 与 mypy 做静态检查。

时区约定
--------
历史数据中的 `created_at` / `updated_at` 是「naive UTC」（由
`datetime.utcnow()` 写入）。为了不与既有数据产生比较歧义，
这里继续写 naive UTC，但内部用 `datetime.now(timezone.utc)` 生成，
避开 Python 3.12 起已被废弃的 `utcnow()`。
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, MetaData, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# 统一命名约束，避免 SQLite/MySQL 自动生成的约束名不可控
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def utc_now() -> datetime:
    """
    生成与历史数据兼容的 naive UTC 时间戳

    `datetime.utcnow()` 在 Python 3.12 起废弃，这里用 tz-aware 的时间
    去掉时区信息，得到等价的 naive UTC。
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """
    全项目唯一的声明式基类

    约定表名使用 snake_case 复数形式，由各模型显式声明 `__tablename__`。
    """

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class TimestampMixin:
    """
    创建/更新时间字段 Mixin

    `updated_at` 用 `onupdate` 让 SQLAlchemy 在 UPDATE 时自动刷新，
    不依赖数据库端的 ON UPDATE CURRENT_TIMESTAMP（MySQL 专有，
    SQLite 不支持，跨平台行为不一致）。
    """

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
        server_default=func.now(),
        comment="创建时间",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
        onupdate=utc_now,
        server_default=func.now(),
        comment="更新时间",
    )


class SoftDeleteMixin:
    """软删除标记，配合各 Repository 的 `is_deleted == False` 过滤使用"""

    is_deleted: Mapped[bool] = mapped_column(
        default=False,
        server_default="0",
        comment="是否删除",
    )
