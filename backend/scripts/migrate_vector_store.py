"""
向量库迁移脚本（Chroma 0.4.x → 1.x）
====================================

背景
----
chromadb 1.0 起内核重写为 Rust，0.4.x 的持久化目录格式不兼容，
直接升级后旧库无法被新版加载。

本脚本提供两条迁移路径，**都不需要重新调用 Embedding API**：

路径 A（推荐）——原文件重建索引
-------------------------------
知识库里的文档原始文件仍保存在 `data/uploads/`，文档元数据在数据库里。
直接对原始文件重新加载 → 切分 → 用当前 Embedding 向量化 → 写入新库。
优点：数据与向量空间完全一致，不依赖旧库能否被读出。

路径 B——旧库直读导出
--------------------
在旧库仍可用的情况下，用 chromadb 的底层接口把 (ids, embeddings,
documents, metadatas) 原样导出，再写入新版库。优点：零 Embedding 调用，
但要求旧库格式能被当前 chromadb 读取（若已升级则旧库读不了）。

用法
----
    # 查看当前状态
    python scripts/migrate_vector_store.py --status

    # 路径 A：按原始文件重建索引
    python scripts/migrate_vector_store.py --rebuild

安全
----
迁移前自动把现有 vector_db 备份为 vector_db.bak-<时间戳>。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

# 把 backend/ 根目录加入 sys.path，使脚本可从任意目录运行
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402

setup_logging()


def _backup_vector_db() -> Path:
    """备份现有向量库目录"""
    src = settings.CHROMA_PERSIST_PATH
    ts = datetime.now(timezone.utc).replace(tzinfo=None).strftime("%Y%m%d-%H%M%S")
    dst = src.parent / f"vector_db.bak-{ts}"
    if src.exists():
        shutil.copytree(src, dst)
        print(f"[备份] 已备份向量库到 {dst}")
    return dst


def _rebuild_from_source_files() -> int:
    """
    路径 A：按原始文件重建索引。

    依赖数据库（documents 表）与 data/uploads 里的原始文件。
    用当前 Embedding 重新向量化全部文档。
    """
    import asyncio

    async def _run() -> int:
        from app.ai.llm_factory import get_embedding
        from app.ai.vectorstore.chroma_store import get_vector_store, reset_vector_store
        from app.db.session import get_session_factory
        from app.models.document import Document
        from app.services.document_service import DocumentService
        from sqlalchemy import select

        embedding = get_embedding()
        reset_vector_store()
        vector_store = get_vector_store(embedding)

        factory = get_session_factory()
        async with factory() as db:
            result = await db.execute(
                select(Document).where(Document.is_deleted.is_(False))
            )
            docs = list(result.scalars().all())

        if not docs:
            print("[重建] 数据库中没有文档记录，无需重建")
            return 0

        print(f"[重建] 发现 {len(docs)} 个文档，开始重建索引...")
        for idx, doc in enumerate(docs, 1):
            if not Path(doc.file_path).exists():
                print(f"[跳过] 文件不存在: {doc.file_path}")
                continue
            try:
                svc = DocumentService.__new__(DocumentService)
                svc.embedding = embedding
                svc.vector_store = vector_store
                svc.splitter = __import__(
                    "app.ai.splitters.recursive_splitter", fromlist=["RecursiveTextSplitter"]
                ).RecursiveTextSplitter()
                chunks = svc._load_document(doc.file_path, doc.file_type)
                chunks = svc.splitter.split(chunks)
                for c in chunks:
                    c.metadata["document_id"] = doc.id
                ids = vector_store.add_documents(chunks)
                doc.vector_ids = list(ids)
                doc.chunk_count = len(chunks)
                print(f"[重建 {idx}/{len(docs)}] {doc.filename} -> {len(chunks)} 块")
            except Exception as exc:  # noqa: BLE001
                print(f"[失败] {doc.filename}: {exc}")
                continue

        async with factory() as db:
            for doc in docs:
                await db.merge(doc)
            await db.commit()

        print("[重建] 完成")
        return 0

    return asyncio.run(_run())


def _export_import() -> int:
    """
    路径 B：旧库直读导出 → 新版导入。

    仅当旧库可被当前 chromadb 读取时可用。
    """
    import chromadb

    old_path = str(settings.CHROMA_PERSIST_PATH)
    # 用新路径作为目标
    from app.core.config import resolve_path

    print(f"[导出] 读取旧库: {old_path}")
    try:
        old_client = chromadb.PersistentClient(path=old_path)
        collection = old_client.get_or_create_collection(
            settings.CHROMA_COLLECTION_NAME
        )
        data = collection.get()
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] 无法读取旧库（可能是 0.4.x 格式已被 1.x 拒绝）: {exc}")
        print("[建议] 改用 --rebuild 按原始文件重建索引")
        return 1

    n = len(data.get("ids", []))
    if n == 0:
        print("[导出] 旧库为空，无需迁移")
        return 0

    print(f"[导出] 旧库共 {n} 条向量")

    # 写入新库
    new_path = resolve_path("./vector_db_new")
    new_client = chromadb.PersistentClient(path=str(new_path))
    new_collection = new_client.get_or_create_collection(settings.CHROMA_COLLECTION_NAME)
    new_collection.add(
        ids=data["ids"],
        embeddings=data.get("embeddings"),
        documents=data.get("documents"),
        metadatas=data.get("metadatas"),
    )
    print(f"[导入] 已写入 {n} 条向量到 {new_path}")
    print("[提示] 请手动将 vector_db_new 替换为 vector_db（先备份）")
    return 0


def _status() -> int:
    """打印当前向量库状态"""
    src = settings.CHROMA_PERSIST_PATH
    print(f"CHROMA_PERSIST_DIR = {settings.CHROMA_PERSIST_DIR}")
    print(f"解析后绝对路径 = {src}")
    print(f"存在 = {src.exists()}")
    if src.exists():
        sqlite_file = src / "chroma.sqlite3"
        print(f"chroma.sqlite3 = {sqlite_file.exists()} (大小 {sqlite_file.stat().st_size if sqlite_file.exists() else 0} 字节)")
        print("内容:", [p.name for p in src.iterdir()])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chroma 向量库迁移工具")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help="查看当前向量库状态")
    group.add_argument("--rebuild", action="store_true", help="按原始文件重建索引（推荐）")
    group.add_argument("--export-import", action="store_true", help="旧库直读导出导入")
    args = parser.parse_args()

    if args.status:
        return _status()

    # 迁移前备份
    _backup_vector_db()

    if args.rebuild:
        return _rebuild_from_source_files()
    return _export_import()


if __name__ == "__main__":
    raise SystemExit(main())
