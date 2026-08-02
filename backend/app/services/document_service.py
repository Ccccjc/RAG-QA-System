"""
文档管理服务
"""
import asyncio
import os
import json
from typing import List, Optional
from pathlib import Path
from fastapi import UploadFile

from langchain_community.vectorstores import Chroma

from app.core.config import settings
from app.core.exceptions import DocumentUploadException, DocumentNotFoundException
from app.models.document import Document
from app.repositories.document_repo import DocumentRepository
from app.ai.loaders.pdf_loader import PDFLoader
from app.ai.loaders.txt_loader import TXTLoader
from app.ai.loaders.docx_loader import DOCXLoader
from app.ai.loaders.markdown_loader import MarkdownLoader
from app.ai.splitters.recursive_splitter import RecursiveTextSplitter
from app.ai.embeddings.zhipu_embedding import ZhipuEmbedding
from app.schemas.document import DocumentResponse


class DocumentService:
    """文档管理服务"""

    def __init__(
        self,
        document_repo: DocumentRepository,
        vector_store: Chroma,
        embedding: ZhipuEmbedding
    ):
        self.document_repo = document_repo
        self.vector_store = vector_store
        self.embedding = embedding
        self.splitter = RecursiveTextSplitter()

        # 确保上传目录存在
        Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

    async def upload(self, file: UploadFile) -> Document:
        """
        上传文档

        Args:
            file: 上传的文件

        Returns:
            文档对象
        """
        # 1. 验证文件类型
        file_type = self._get_file_type(file.filename)
        if not file_type:
            raise DocumentUploadException(f"不支持的文件类型: {file.filename}")

        # 2. 保存文件
        file_path = await self._save_file(file)

        # 3. 创建文档记录
        document = Document(
            filename=file.filename,
            file_path=file_path,
            file_type=file_type,
            file_size=0,
            status="processing"
        )
        document = await self.document_repo.save(document)

        try:
            # 4. 加载文档
            docs = self._load_document(file_path, file_type)

            # 5. 文本切分
            chunks = self.splitter.split(docs)

            # 6. 添加文档 ID 到 metadata
            for chunk in chunks:
                chunk.metadata["document_id"] = document.id

            # 7. 向量化存储
            vector_ids = await self._add_to_vector_store(chunks, document.id)

            # 8. 更新文档信息
            document.chunk_count = len(chunks)
            document.file_size = os.path.getsize(file_path)
            await self.document_repo.update_vector_ids(document.id, vector_ids)

            return document

        except Exception as e:
            await self.document_repo.update_status(
                document.id,
                "failed",
                str(e)
            )
            raise DocumentUploadException(f"文档处理失败: {str(e)}")

    def _get_file_type(self, filename: str) -> str | None:
        """获取文件类型"""
        ext = filename.lower().rsplit(".", 1)[-1]
        supported_types = {"pdf", "txt", "docx", "md"}
        return ext if ext in supported_types else None

    async def _save_file(self, file: UploadFile) -> str:
        """保存上传文件"""
        file_path = os.path.join(settings.UPLOAD_DIR, file.filename)

        # 处理文件名冲突
        counter = 1
        while os.path.exists(file_path):
            name, ext = os.path.splitext(file.filename)
            file_path = os.path.join(settings.UPLOAD_DIR, f"{name}_{counter}{ext}")
            counter += 1

        # 写入文件
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        return file_path

    def _load_document(self, file_path: str, file_type: str):
        """加载文档"""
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

    async def _add_to_vector_store(self, chunks: list, document_id: int) -> List[str]:
        """添加到向量存储（在线程池中运行，避免阻塞事件循环）"""
        loop = asyncio.get_event_loop()
        ids = await loop.run_in_executor(None, self.vector_store.add_documents, chunks)
        return ids

    async def get_document(self, doc_id: int) -> Document:
        """获取文档"""
        document = await self.document_repo.get_by_id(doc_id)
        if not document:
            raise DocumentNotFoundException(doc_id)
        return document

    async def get_documents(self, skip: int = 0, limit: int = 100) -> tuple:
        """获取文档列表"""
        documents = await self.document_repo.get_all(skip, limit)
        total = await self.document_repo.count()
        return documents, total

    async def delete_document(self, doc_id: int) -> bool:
        """删除文档"""
        document = await self.get_document(doc_id)

        # 删除向量数据
        if document.vector_ids:
            self.vector_store.delete(ids=document.vector_ids)

        # 删除文件
        if os.path.exists(document.file_path):
            os.remove(document.file_path)

        # 软删除数据库记录
        return await self.document_repo.delete(doc_id)
