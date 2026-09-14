"""
文档管理服务
============

负责文档上传 → 落盘 → 加载 → 切分 → 向量化 → 状态更新的完整入库链路，
以及文档查询 / 删除。

相比旧版的改进
--------------
1. **异步派发用 asyncio.to_thread**
   替代手写 `loop.run_in_executor(None, ...)`，语义更清晰（Python 3.9+）。

2. **路径统一走 settings.UPLOAD_PATH（绝对路径）**
   旧版 `Path(settings.UPLOAD_DIR).mkdir(...)` 用的是相对路径，
   换目录启动会导致上传目录漂移。

3. **文件类型校验走配置**
   允许的扩展名从 settings.ALLOWED_EXTENSIONS 读取，不再硬编码。

4. **补偿删除逻辑保留**
   向量写成功但 DB 更新失败时回滚向量（避免孤儿向量），
   这是旧版修过的线上 bug，逻辑原样保留。
"""
from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Optional

from fastapi import UploadFile

from app.ai.embeddings.cached_embedding import CachedNormalizedEmbeddings
from app.ai.loaders import DOCXLoader, MarkdownLoader, PDFLoader, TXTLoader
from app.ai.splitters.recursive_splitter import RecursiveTextSplitter
from app.core.config import settings
from app.core.exceptions import (
    DocumentNotFoundException,
    DocumentTypeNotSupportedException,
    DocumentUploadException,
)
from app.core.logging import get_logger
from app.models.document import Document
from app.repositories.document_repo import DocumentRepository

logger = get_logger(__name__)

if TYPE_CHECKING:
    from langchain_chroma import Chroma


class DocumentService:
    """文档管理服务"""

    def __init__(
        self,
        document_repo: DocumentRepository,
        vector_store: Chroma,
        embedding: CachedNormalizedEmbeddings,
    ) -> None:
        self.document_repo = document_repo
        self.vector_store = vector_store
        self.embedding = embedding
        self.splitter = RecursiveTextSplitter()

    # ------------------------------------------------------------------ #
    # 上传
    # ------------------------------------------------------------------ #
    async def upload(self, file: UploadFile, user_id: Optional[int] = None) -> Document:
        """
        上传文档并完成入库

        Args:
            file: 上传的文件
            user_id: 归属用户；鉴权关闭时为 None（单租户）

        Returns:
            已入库的文档对象（status=completed）

        Raises:
            DocumentTypeNotSupportedException: 文件类型不支持
            DocumentUploadException: 处理失败
        """
        # 1. 校验文件类型
        file_type = self._get_file_type(file.filename or "")
        if file_type is None:
            raise DocumentTypeNotSupportedException(
                file.filename or "", settings.ALLOWED_EXTENSIONS
            )

        # 2. 保存文件（含文件名净化与去重）
        file_path = await self._save_file(file)

        # 3. 创建文档记录
        # filename 必须取自落盘后的路径而非 file.filename：
        # _save_file 会在重名时追加 _1/_2 后缀，
        # 用原名入库会导致数据库/磁盘/向量 metadata 三方文件名不一致
        document = Document(
            filename=os.path.basename(file_path),
            file_path=file_path,
            file_type=file_type,
            file_size=0,
            status="processing",
            user_id=user_id,
        )
        document = await self.document_repo.save(document)

        vector_ids: list[str] = []
        try:
            # 4. 加载文档（同步阻塞 I/O → 线程池）
            docs = await asyncio.to_thread(self._load_document, file_path, file_type)

            # 5. 文本切分
            chunks = await asyncio.to_thread(self.splitter.split, docs)

            # 6. 注入 document_id 与归属用户到 metadata
            #    user_id 供检索时按用户过滤（多租户隔离）；单租户
            #    （user_id=None）时不写入，避免 Chroma 元数据出现 None。
            for chunk in chunks:
                chunk.metadata["document_id"] = document.id
                if user_id is not None:
                    chunk.metadata["user_id"] = user_id

            # 7. 向量化存储（同步阻塞 → 线程池）
            vector_ids = await asyncio.to_thread(
                self.vector_store.add_documents, chunks
            )

            # 8. 更新文档信息（chunk_count / file_size / status）
            document.chunk_count = len(chunks)
            document.file_size = os.path.getsize(file_path)
            await self.document_repo.update_vector_ids(
                document,
                list(vector_ids),
                chunk_count=document.chunk_count,
                file_size=document.file_size,
            )

            return document

        except Exception as exc:  # noqa: BLE001 - 统一转业务异常并补偿
            # 补偿删除：向量已写入 Chroma 但 DB 更新失败时，
            # 这些向量会变成无主数据。这里尽力回滚，失败只记日志。
            if vector_ids:
                try:
                    await asyncio.to_thread(self.vector_store.delete, ids=vector_ids)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "向量回滚失败，遗留孤儿向量 document_id=%s ids=%s",
                        document.id,
                        vector_ids,
                    )

            await self.document_repo.update_status(document, "failed", str(exc))
            raise DocumentUploadException(
                f"文档处理失败: {exc}", detail=str(exc)
            ) from exc

    # ------------------------------------------------------------------ #
    # 查询 / 删除
    # ------------------------------------------------------------------ #
    async def get_document(self, doc_id: int, user_id: Optional[int] = None) -> Document:
        """获取文档（按用户收窄，避免越权读取他人文档）"""
        document = await self.document_repo.get_by_id(doc_id, user_id)
        if not document:
            raise DocumentNotFoundException(doc_id)
        return document

    async def get_documents(
        self, skip: int = 0, limit: int = 100, user_id: Optional[int] = None
    ) -> tuple[list[Document], int]:
        """获取文档列表及总数（按用户收窄）"""
        documents = await self.document_repo.get_all(skip, limit, user_id)
        total = await self.document_repo.count(user_id)
        return documents, total

    async def delete_document(self, doc_id: int, user_id: Optional[int] = None) -> bool:
        """删除文档（向量 + 文件 + 软删除记录，按用户收窄）"""
        document = await self.get_document(doc_id, user_id)

        # 删除向量数据
        if document.vector_ids:
            await asyncio.to_thread(self.vector_store.delete, ids=document.vector_ids)

        # 删除原始文件
        if os.path.exists(document.file_path):
            try:
                os.remove(document.file_path)
            except OSError as exc:
                # 文件删除失败不阻断软删除（可能被占用），仅记录
                logger.warning("删除文件失败 %s: %s", document.file_path, exc)

        # 软删除数据库记录
        return await self.document_repo.delete(doc_id, user_id)

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    @staticmethod
    def _get_file_type(filename: str) -> Optional[str]:
        """根据扩展名判断文件类型，不支持返回 None"""
        if "." not in filename:
            return None
        ext = filename.lower().rsplit(".", 1)[-1]
        return ext if ext in settings.ALLOWED_EXTENSIONS else None

    async def _save_file(self, file: UploadFile) -> str:
        """保存上传文件（净化文件名 + 去重 + 大小校验），返回落盘路径"""
        safe_filename = self._sanitize_filename(file.filename or "")
        file_path = os.path.join(settings.UPLOAD_PATH, safe_filename)

        # 处理文件名冲突
        counter = 1
        while os.path.exists(file_path):
            name, ext = os.path.splitext(safe_filename)
            file_path = os.path.join(settings.UPLOAD_PATH, f"{name}_{counter}{ext}")
            counter += 1

        # 分块读取 + 写入，边读边校验大小，避免大文件一次性读入内存
        size = 0
        with open(file_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):  # 1MB 分块
                size += len(chunk)
                if size > settings.MAX_UPLOAD_SIZE:
                    f.close()
                    os.remove(file_path)
                    raise DocumentUploadException(
                        f"文件大小超过限制 {settings.MAX_UPLOAD_SIZE // (1024 * 1024)}MB"
                    )
                f.write(chunk)

        return file_path

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        """净化文件名：去除路径分隔符与危险字符，防止路径穿越"""
        name = os.path.basename(filename.replace("\\", "/"))
        name = "".join(ch for ch in name if ch >= " " and ch != "\x7f").strip()
        if not name:
            raise DocumentUploadException("无效的文件名")
        return name

    @staticmethod
    def _load_document(file_path: str, file_type: str) -> list:
        """按类型加载文档（同步，在线程池中执行）"""
        loaders = {
            "pdf": PDFLoader,
            "txt": TXTLoader,
            "docx": DOCXLoader,
            "md": MarkdownLoader,
        }
        loader_cls = loaders.get(file_type)
        if loader_cls is None:
            raise DocumentUploadException(f"不支持的文件类型: {file_type}")
        return loader_cls(file_path).load()
