"""运行层（Harness Layer）

职责：把「语料 → 索引 → 检索 → 指标」这条链路串起来，并且**复用线上实现**。

复用点（刻意不另写一套）
------------------------
- 切分：`app.ai.splitters.RecursiveTextSplitter`（含内容哈希 chunk_id）
- 检索：`app.ai.retrievers.VectorRetriever`（含余弦换算、阈值口径、去重、MMR）
- 重排：`app.ai.rerank.LLMReranker`（含解析容错与降级）
- 向量化：`app.ai.llm_factory.get_embedding`（含 L2 归一化与缓存装饰器）

评估索引隔离
------------
评估语料写入**独立 collection**（默认 `rag_eval`），与线上 `rag_knowledge`
互不干扰；`--rebuild` 只重建评估集合，不会动到任何线上数据。
"""
from __future__ import annotations

import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional, Sequence

from langchain_core.documents import Document

from app.ai.llm_factory import get_embedding
from app.ai.loaders import DOCXLoader, MarkdownLoader, PDFLoader, TXTLoader
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.ai.splitters.recursive_splitter import RecursiveTextSplitter
from app.core.config import settings
from evals.metrics import ChunkHit, GroundTruth, QueryOutcome

if TYPE_CHECKING:
    from langchain_chroma import Chroma

DEFAULT_CORPUS_DIR = Path("evals/corpus")
DEFAULT_PERSIST_DIR = Path("evals/.index")
DEFAULT_COLLECTION = "rag_eval"

_TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
_LOADERS = {
    ".txt": TXTLoader,
    ".md": MarkdownLoader,
    ".markdown": MarkdownLoader,
    ".docx": DOCXLoader,
    ".pdf": PDFLoader,
}


# --------------------------------------------------------------------------- #
# 语料
# --------------------------------------------------------------------------- #
def list_corpus_files(corpus_dir: Path | str) -> list[Path]:
    """列出语料目录下受支持的文件（按名称排序，保证可复现）"""
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"语料目录不存在: {corpus_dir.resolve()}")
    files = [
        p
        for p in sorted(corpus_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in _LOADERS
        and not p.name.startswith(".")
        and not p.name.startswith("_")
    ]
    if not files:
        raise FileNotFoundError(f"语料目录下没有可加载的文档: {corpus_dir.resolve()}")
    return files


def load_corpus_documents(corpus_dir: Path | str) -> list[Document]:
    """用与线上一致的加载器读取语料，并补齐 source_file / file_type / document_id"""
    documents: list[Document] = []
    for doc_index, path in enumerate(list_corpus_files(corpus_dir), start=1):
        loader_cls = _LOADERS[path.suffix.lower()]
        loaded = loader_cls(str(path)).load()
        for doc in loaded:
            doc.metadata.setdefault("source_file", path.name)
            doc.metadata.setdefault("file_type", path.suffix.lstrip(".").lower())
            doc.metadata["document_id"] = doc_index
        documents.extend(loaded)
    return documents


def load_corpus_texts(corpus_dir: Path | str) -> dict[str, str]:
    """
    读取纯文本语料原文（供题集校验使用）

    只覆盖 txt/md：题集校验需要「逐字比对事实」，二进制格式（pdf/docx）
    不做原文比对，其 expected_facts 的校验会被跳过。
    """
    texts: dict[str, str] = {}
    for path in list_corpus_files(corpus_dir):
        if path.suffix.lower() in _TEXT_SUFFIXES:
            texts[path.name] = path.read_text(encoding="utf-8", errors="ignore")
    return texts


# --------------------------------------------------------------------------- #
# 索引
# --------------------------------------------------------------------------- #
def chunk_documents(documents: Sequence[Document]) -> list[Document]:
    """按线上参数切分（chunk_size / chunk_overlap / 中文分隔符）"""
    return RecursiveTextSplitter().split(list(documents))


def build_index(
    chunks: Sequence[Document],
    persist_dir: Path | str = DEFAULT_PERSIST_DIR,
    collection: str = DEFAULT_COLLECTION,
) -> "Chroma":
    """建立（或重建）独立的评估索引"""
    from langchain_chroma import Chroma

    persist_dir = Path(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    _drop_collection(persist_dir, collection)

    store = Chroma(
        collection_name=collection,
        persist_directory=str(persist_dir),
        embedding_function=get_embedding(),
    )
    if chunks:
        store.add_documents(list(chunks))
    return store


def open_index(
    persist_dir: Path | str = DEFAULT_PERSIST_DIR,
    collection: str = DEFAULT_COLLECTION,
) -> "Chroma":
    """打开已有评估索引"""
    from langchain_chroma import Chroma

    persist_dir = Path(persist_dir)
    if not persist_dir.is_dir():
        raise FileNotFoundError(
            f"评估索引不存在: {persist_dir.resolve()}，先执行一次不带 --no-rebuild 的运行"
        )
    return Chroma(
        collection_name=collection,
        persist_directory=str(persist_dir),
        embedding_function=get_embedding(),
    )


def _drop_collection(persist_dir: Path, collection: str) -> None:
    """删除同名 collection（只作用于评估索引目录）"""
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(name=collection)
    except Exception:  # noqa: BLE001 - 不存在即无需删除
        pass
    finally:
        del client


def purge_index(persist_dir: Path | str = DEFAULT_PERSIST_DIR) -> None:
    """彻底删除评估索引目录"""
    persist_dir = Path(persist_dir)
    if persist_dir.exists():
        shutil.rmtree(persist_dir)


# --------------------------------------------------------------------------- #
# 设置覆盖
# --------------------------------------------------------------------------- #
@contextmanager
def override_settings(**kwargs) -> Iterator[None]:
    """
    临时覆盖 Settings 字段

    VectorRetriever 在调用时读 `settings.RETRIEVAL_STRATEGY` /
    `settings.ENABLE_CONTEXT_DEDUP`，因此做对照实验只需在调用前后改这两个值，
    无需复制一份检索实现。
    """
    previous = {key: getattr(settings, key) for key in kwargs}
    try:
        for key, value in kwargs.items():
            setattr(settings, key, value)
        yield
    finally:
        for key, value in previous.items():
            setattr(settings, key, value)


# --------------------------------------------------------------------------- #
# 跑分
# --------------------------------------------------------------------------- #
def run_retrieval(
    store: "Chroma",
    truths: Sequence[GroundTruth],
    top_k: int,
    strategy: Optional[str] = None,
    dedup: Optional[bool] = None,
) -> list[QueryOutcome]:
    """
    对全部题目执行一次检索

    检索取 top_k 条（不过阈值），阈值在指标层作为自变量扫描——
    这样「一次检索」就能评估所有阈值，不必对每个阈值重跑一遍。
    """
    override: dict = {}
    if strategy is not None:
        override["RETRIEVAL_STRATEGY"] = strategy
    if dedup is not None:
        override["ENABLE_CONTEXT_DEDUP"] = dedup

    retriever = VectorRetriever(store, top_k=top_k)
    outcomes: list[QueryOutcome] = []

    with override_settings(**override):
        for truth in truths:
            scored = retriever.retrieve_with_scores(truth.question, top_k=top_k)
            outcomes.append(
                QueryOutcome(
                    truth=truth,
                    ranked=[
                        ChunkHit(
                            chunk_id=chunk.id,
                            doc_name=chunk.document_name,
                            score=score,
                            content=chunk.content,
                        )
                        for chunk, score in scored
                    ],
                )
            )
    return outcomes


async def run_rerank(outcomes: Sequence[QueryOutcome]) -> list[QueryOutcome]:
    """
    对检索结果再跑一层 LLM 重排

    重排只改顺序、不改分数（见 ai/rerank/base.py 的契约），
    因此阈值扫描的结果不受影响，变的只是「谁进 top_k」。
    """
    from app.ai.llm_factory import get_llm
    from app.ai.rerank import LLMReranker

    reranker = LLMReranker(get_llm())
    reranked: list[QueryOutcome] = []

    for outcome in outcomes:
        chunks = _to_chunks(outcome)
        ordered = await reranker.rerank(outcome.truth.question, chunks)
        by_id = {hit.chunk_id: hit for hit in outcome.ranked}
        reranked.append(
            QueryOutcome(
                truth=outcome.truth,
                ranked=[
                    ChunkHit(
                        chunk_id=c.id,
                        doc_name=c.document_name,
                        score=getattr(c, "score", by_id.get(c.id, _DUMMY).score),
                        content=c.content,
                    )
                    for c in ordered
                ],
            )
        )
    return reranked


def _to_chunks(outcome: QueryOutcome):
    from app.schemas.document import DocumentChunk

    return [
        DocumentChunk(
            id=hit.chunk_id,
            content=hit.content,
            document_id=0,
            document_name=hit.doc_name,
            score=hit.score,
        )
        for hit in outcome.ranked
    ]


_DUMMY = ChunkHit(chunk_id="", doc_name="", score=0.0, content="")


# --------------------------------------------------------------------------- #
# 描述信息（写进报告，保证结果可复现）
# --------------------------------------------------------------------------- #
def describe_environment(
    corpus_dir: Path | str, dataset: Path | str, store: "Chroma"
) -> dict:
    embedding = get_embedding()
    provider = settings.resolved_embedding_provider
    return {
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model": settings.get_provider_model(settings.LLM_PROVIDER or ""),
        "embedding_provider": provider,
        "embedding_model": settings.get_provider_embedding_model(provider),
        "embedding_is_mock": bool(getattr(embedding, "is_mock", False)),
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "retrieve_top_k": settings.RETRIEVE_TOP_K,
        "min_similarity_threshold": settings.MIN_SIMILARITY_THRESHOLD,
        "min_similarity_threshold_mock": settings.MIN_SIMILARITY_THRESHOLD_MOCK,
        "retrieval_strategy": settings.RETRIEVAL_STRATEGY,
        "enable_context_dedup": settings.ENABLE_CONTEXT_DEDUP,
        "rerank_strategy": settings.RERANK_STRATEGY,
        "vector_count": _count(store),
        "corpus_dir": str(Path(corpus_dir).resolve()),
        "dataset": str(Path(dataset).resolve()),
    }


def _count(store: "Chroma") -> int:
    try:
        return int(store._collection.count())  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return -1
