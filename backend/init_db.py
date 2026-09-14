"""
数据库初始化脚本
================

建表入口。应用启动时 lifespan 也会自动建表，
此脚本用于显式手动初始化（如 CI、容器镜像构建阶段）。

用法：
    python init_db.py
"""
from __future__ import annotations

import asyncio

from app.core.logging import setup_logging
from app.db.session import init_db


async def main() -> None:
    setup_logging()
    await init_db()
    print("[OK] 数据库表创建完成")


if __name__ == "__main__":
    asyncio.run(main())
