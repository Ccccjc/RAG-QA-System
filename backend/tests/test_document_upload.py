"""
文档上传的 P0 回归测试

锁定两个真实造成过线上数据不一致的缺陷：

1. 文件名三方不一致
   入库写的是上传时的原始文件名，磁盘落盘和向量 metadata 用的却是
   去重改名后的名字（test.txt → test_1.txt）。数据库、磁盘、向量库
   三方对不上，删除和溯源都会踩空。

2. 孤儿向量
   向量写入 Chroma 成功、但数据库更新失败时，旧代码只把文档标成 failed，
   已经写进去的向量无人认领。重复上传会不断产生重复向量。

这里用替身对象顶替 Repository 和向量库，不依赖 MySQL / Chroma。

注意：新版 DocumentService._save_file 使用 settings.UPLOAD_PATH（绝对路径），
测试通过 monkeypatch 把 UPLOAD_DIR 指向临时目录即可（resolve_path 会识别
绝对路径并直接返回）。
"""
from __future__ import annotations

import os

import pytest

from app.core.config import settings
from app.core.exceptions import DocumentUploadException
from app.services.document_service import DocumentService


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class FakeUploadFile:
    """UploadFile 的最小替身：filename + 按分块语义的异步 read()

    新版 DocumentService._save_file 以 `while chunk := await file.read(n)`
    流式落盘，依赖「读尽后返回空字节」的 EOF 语义。
    替身必须按 chunk_size 切片并前移游标，耗尽后返回 b""，
    否则服务端会一直读到超过大小上限才停。
    """

    def __init__(self, filename: str, content: bytes = b"hello"):
        self.filename = filename
        self._content = content
        self._cursor = 0

    async def read(self, chunk_size: int = -1) -> bytes:
        # chunk_size <= 0 表示一次性读完；否则按窗口切片
        if chunk_size is None or chunk_size <= 0:
            data, self._cursor = self._content[self._cursor:], len(self._content)
            return data
        data = self._content[self._cursor : self._cursor + chunk_size]
        self._cursor += len(data)
        return data


class FakeDocumentRepo:
    def __init__(self, fail_on_update: bool = False):
        self.saved = None
        self.status = None
        self.updated_vector_ids = None
        self._fail_on_update = fail_on_update

    async def save(self, document):
        document.id = 1
        self.saved = document
        return document

    async def update_vector_ids(self, document, vector_ids, chunk_count=None, file_size=None):
        if self._fail_on_update:
            raise RuntimeError("数据库连接中断")
        self.updated_vector_ids = (document.id, vector_ids, chunk_count, file_size)
        return True

    async def update_status(self, document, status, error=None):
        self.status = (document.id, status, error)
        return True


class FakeVectorStore:
    def __init__(self, fail_on_add: bool = False):
        self.added = []
        self.chunks = []
        self.deleted = []
        self._fail_on_add = fail_on_add

    def add_documents(self, chunks):
        if self._fail_on_add:
            raise RuntimeError("Chroma 写入失败")
        self.chunks.append(list(chunks))
        ids = [f"vec-{i}" for i in range(len(chunks))]
        self.added.append(ids)
        return ids

    def delete(self, ids=None):
        self.deleted.append(list(ids or []))


class FakeSplitter:
    """避免依赖 langchain-text-splitters，返回固定 chunk"""

    def split(self, documents):
        return list(documents)


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    """把上传目录指向临时目录，避免污染真实的 uploads/"""
    target = tmp_path / "uploads"
    target.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(target))
    return target


def make_service(repo, vector_store):
    svc = DocumentService(
        document_repo=repo,
        vector_store=vector_store,
        embedding=object(),   # 本用例不触发向量化，用占位对象即可
    )
    # 替换 splitter 为假实现，避免依赖 langchain 切分器
    svc.splitter = FakeSplitter()
    return svc


# --------------------------------------------------------------------------- #
# 文件名三方一致
# --------------------------------------------------------------------------- #
class TestFilenameConsistency:
    async def test_filename_follows_actual_disk_path(self, upload_dir):
        repo, store = FakeDocumentRepo(), FakeVectorStore()
        service = make_service(repo, store)

        document = await service.upload(FakeUploadFile("test.txt", b"first"))

        assert document.filename == "test.txt"
        assert document.file_path == os.path.join(str(upload_dir), "test.txt")

    async def test_duplicate_name_is_recorded_with_suffix(self, upload_dir):
        repo, store = FakeDocumentRepo(), FakeVectorStore()

        await make_service(repo, store).upload(FakeUploadFile("test.txt", b"first"))
        second = await make_service(repo, store).upload(FakeUploadFile("test.txt", b"second"))

        assert second.filename == "test_1.txt", (
            "数据库文件名必须取自落盘路径，而不是上传时的原始文件名"
        )
        assert os.path.basename(second.file_path) == "test_1.txt"
        assert os.path.exists(second.file_path)

    async def test_filename_matches_basename_of_stored_path(self, upload_dir):
        repo, store = FakeDocumentRepo(), FakeVectorStore()
        service = make_service(repo, store)

        for name in ["a.txt", "b.txt", "a.txt", "a.txt"]:
            doc = await service.upload(FakeUploadFile(name, b"content"))
            assert doc.filename == os.path.basename(doc.file_path)


# --------------------------------------------------------------------------- #
# 归属用户写入 chunk 元数据（多租户检索隔离的前提）
# --------------------------------------------------------------------------- #
class TestChunkOwnershipMetadata:
    async def test_user_id_is_injected_into_chunk_metadata(self, upload_dir):
        repo, store = FakeDocumentRepo(), FakeVectorStore()
        service = make_service(repo, store)

        await service.upload(FakeUploadFile("owned.txt", b"content"), user_id=42)

        metas = [c.metadata for c in store.chunks[-1]]
        assert metas, "应当写入了向量"
        assert all(m.get("user_id") == 42 for m in metas), (
            "chunk 元数据必须带 user_id，检索才能按用户过滤"
        )

    async def test_single_tenant_upload_omits_user_id(self, upload_dir):
        """单租户（user_id=None）不写入 user_id，避免 Chroma 元数据出现 None"""
        repo, store = FakeDocumentRepo(), FakeVectorStore()
        service = make_service(repo, store)

        await service.upload(FakeUploadFile("anon.txt", b"content"))

        metas = [c.metadata for c in store.chunks[-1]]
        assert all("user_id" not in m for m in metas)


# --------------------------------------------------------------------------- #
# 孤儿向量
# --------------------------------------------------------------------------- #
class TestOrphanVectorCleanup:
    async def test_successful_upload_persists_vector_ids(self, upload_dir):
        repo, store = FakeDocumentRepo(), FakeVectorStore()
        service = make_service(repo, store)

        await service.upload(FakeUploadFile("ok.txt", b"some content"))

        assert store.added, "应当写入了向量"
        assert repo.updated_vector_ids is not None
        assert store.deleted == [], "成功路径不应删除任何向量"

    async def test_failed_db_update_rolls_back_vectors(self, upload_dir):
        """向量写成功但数据库更新失败时，已写入的向量必须被清理"""
        repo = FakeDocumentRepo(fail_on_update=True)
        store = FakeVectorStore()
        service = make_service(repo, store)

        with pytest.raises(DocumentUploadException):
            await service.upload(FakeUploadFile("rollback.txt", b"some content"))

        assert store.added, "前置条件：向量确实写进去了"
        assert store.deleted == store.added, "失败后必须删除刚写入的向量，避免留下孤儿"

    async def test_failed_vector_write_does_not_delete_anything(self, upload_dir):
        repo = FakeDocumentRepo()
        store = FakeVectorStore(fail_on_add=True)
        service = make_service(repo, store)

        with pytest.raises(DocumentUploadException):
            await service.upload(FakeUploadFile("novec.txt", b"some content"))

        assert store.deleted == []
        assert repo.status[1] == "failed"

    async def test_failure_marks_document_as_failed(self, upload_dir):
        repo = FakeDocumentRepo(fail_on_update=True)
        service = make_service(repo, FakeVectorStore())

        with pytest.raises(DocumentUploadException):
            await service.upload(FakeUploadFile("bad.txt", b"x"))

        assert repo.status is not None
        assert repo.status[1] == "failed"
