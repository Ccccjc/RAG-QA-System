"""指标层（Metrics Layer）

纯函数、无 IO、无副作用。所有数学边界由 tests/test_eval_metrics.py 锁定。

相关性口径
----------
本项目 RAG 的答案来源是「文档 → chunk」，同一篇文档会被切成多个 chunk，
因此采用**文档级相关性**作为主口径：

    一个 chunk 相关  ⟺  chunk.metadata["source_file"] ∈ ground_truth.relevant_docs

这样指标不会因为 chunk_size 调整而漂移（切得碎一点，Recall 不该变）。
同时保留两个更贴近「业务体感」的指标：

- ``fact_hit``：top-k 上下文中是否出现「回答该问题所必需的事实」字符串。
  这是最接近「用户能不能得到答案」的检索侧代理指标。
- ``refusal_accuracy``：越界问题（知识库里本来就没有答案）是否被正确拒答。
  它衡量的是防幻觉，而不是召回——调高阈值能让它变好，代价是召回下降，
  两个指标的张力正是「阈值该定在多少」的答案来源。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

FactMode = str  # "any" | "all"


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChunkHit:
    """一条检索结果"""

    chunk_id: str
    doc_name: str
    score: float
    content: str


@dataclass(frozen=True)
class GroundTruth:
    """一道评估题的标准答案描述"""

    qid: str
    question: str
    # 答案所在文档（文档级相关性主口径）
    relevant_docs: tuple[str, ...] = ()
    # 回答该问题所必需的事实片段，用于事实命中率
    expected_facts: tuple[str, ...] = ()
    # "any"：命中任意一条即算命中；"all"：必须全部命中（用于跨文档问题）
    fact_mode: FactMode = "any"
    # True 表示语料里本就没有答案，正确行为是拒答
    expected_no_answer: bool = False
    category: str = "single_fact"
    note: str = ""

    @property
    def is_answerable(self) -> bool:
        return not self.expected_no_answer


@dataclass
class QueryOutcome:
    """一道题在某个配置下的检索结果"""

    truth: GroundTruth
    ranked: list[ChunkHit]


@dataclass
class BucketScores:
    """一组题在某个 K / 阈值下的聚合指标"""

    k: int
    threshold: float = 0.0
    n_queries: int = 0
    # 文档级召回：命中的相关文档数 / 相关文档总数，按题目求平均
    doc_recall: float = float("nan")
    # chunk 级精确率：top-k 中来自相关文档的 chunk 占比
    chunk_precision: float = float("nan")
    # 首个相关结果的平均倒数排名
    mrr: float = float("nan")
    # 二值相关性 nDCG
    ndcg: float = float("nan")
    # 事实命中率（不适用时为 None）
    fact_hit: Optional[float] = None
    # 拒答准确率（仅对越界问题；不适用时为 None）
    refusal_accuracy: Optional[float] = None
    # 平均进入上下文的 chunk 数
    avg_kept: float = float("nan")

    def as_dict(self) -> dict:
        return {
            "k": self.k,
            "threshold": self.threshold,
            "n_queries": self.n_queries,
            "doc_recall": _round(self.doc_recall),
            "chunk_precision": _round(self.chunk_precision),
            "mrr": _round(self.mrr),
            "ndcg": _round(self.ndcg),
            "fact_hit": _round(self.fact_hit),
            "refusal_accuracy": _round(self.refusal_accuracy),
            "avg_kept": _round(self.avg_kept),
        }


def _round(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return round(value, digits)


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def apply_threshold(ranked: Sequence[ChunkHit], threshold: float) -> list[ChunkHit]:
    """按相似度阈值过滤（与 ChatService._select_contexts 的口径一致：>=）"""
    return [hit for hit in ranked if hit.score >= threshold]


def unique_docs(ranked: Sequence[ChunkHit]) -> list[str]:
    """按出现顺序去重文档名（同一文档的多个 chunk 只算一次）"""
    seen: list[str] = []
    for hit in ranked:
        if hit.doc_name not in seen:
            seen.append(hit.doc_name)
    return seen


def _mean(values: Iterable[float]) -> float:
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return float("nan")
    return sum(values) / len(values)


# --------------------------------------------------------------------------- #
# 单题指标
# --------------------------------------------------------------------------- #
def recall_at_k(
    ranked: Sequence[ChunkHit], relevant_docs: Sequence[str], k: int
) -> float:
    """文档级 Recall@K = 命中相关文档数 / 相关文档总数"""
    relevant = set(relevant_docs)
    if not relevant:
        return float("nan")
    top_docs = set(unique_docs(ranked[:k]))
    return len(top_docs & relevant) / len(relevant)


def precision_at_k(
    ranked: Sequence[ChunkHit], relevant_docs: Sequence[str], k: int
) -> float:
    """chunk 级 Precision@K = top-k 中来自相关文档的 chunk 数 / 实际返回条数"""
    top = ranked[:k]
    if not top:
        return 0.0
    relevant = set(relevant_docs)
    return sum(1 for hit in top if hit.doc_name in relevant) / len(top)


def reciprocal_rank_at_k(
    ranked: Sequence[ChunkHit], relevant_docs: Sequence[str], k: int
) -> float:
    """RR@K：首个相关结果的倒数排名，无相关结果则为 0"""
    relevant = set(relevant_docs)
    for rank, hit in enumerate(ranked[:k], start=1):
        if hit.doc_name in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked: Sequence[ChunkHit], relevant_docs: Sequence[str], k: int
) -> float:
    """
    文档级二值相关性 nDCG@K

    相关性单位是**文档**，与 ``recall_at_k`` 的 ``unique_docs`` 保持一致：
    先把 top-k 折叠成「文档首现顺序」，再把这个序列当作排名来算 DCG。

    为什么必须先折叠
    ----------------
    若 DCG 按 chunk 累加、而 IDCG 按「相关文档数」归一，**DCG 会超过 IDCG**：
    一个相关文档被切出 5 个 chunk 且全部排在前列时，实测
    ``nDCG@5 = 2.95``，而规范化 nDCG 的理论上限是 1.0。
    根因是两处口径不一致 —— 分子数的是 chunk、分母算的是文档。

    这种「虚高」比没有指标更危险：它让检索效果看起来比真实更好。
    折叠到文档级后，分子分母同为文档数，nDCG ∈ [0, 1] 恒成立。
    """
    relevant = set(relevant_docs)
    if not relevant:
        return float("nan")

    # 文档级排名：同一文档的多个 chunk 只取首次出现的位置计一次分
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc in enumerate(unique_docs(ranked[:k]), start=1)
        if doc in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else float("nan")


def fact_hit_at_k(
    ranked: Sequence[ChunkHit],
    expected_facts: Sequence[str],
    k: int,
    mode: FactMode = "any",
) -> Optional[bool]:
    """top-k 上下文中是否包含必需事实；未声明事实时返回 None（不计入统计）"""
    if not expected_facts:
        return None
    blob = "\n".join(hit.content for hit in ranked[:k])
    if mode == "all":
        return all(fact in blob for fact in expected_facts)
    return any(fact in blob for fact in expected_facts)


# --------------------------------------------------------------------------- #
# 聚合
# --------------------------------------------------------------------------- #
def score_bucket(
    outcomes: Sequence[QueryOutcome],
    k: int,
    threshold: float = 0.0,
) -> BucketScores:
    """
    聚合一组题在「给定 K + 给定阈值」下的指标。

    越界问题（expected_no_answer）只参与 refusal_accuracy 与 avg_kept，
    不进入召回类指标——它们没有相关文档，算召回是没有意义的。
    """
    answerable = [o for o in outcomes if o.truth.is_answerable]
    unanswerable = [o for o in outcomes if not o.truth.is_answerable]

    recalls, precisions, rrs, ndcgs, fact_hits, kept_counts = [], [], [], [], [], []

    for outcome in answerable:
        kept = apply_threshold(outcome.ranked, threshold)
        top = kept[:k]
        docs = outcome.truth.relevant_docs

        recalls.append(recall_at_k(top, docs, k))
        precisions.append(precision_at_k(top, docs, k))
        rrs.append(reciprocal_rank_at_k(top, docs, k))
        ndcgs.append(ndcg_at_k(top, docs, k))
        hit = fact_hit_at_k(top, outcome.truth.expected_facts, k, outcome.truth.fact_mode)
        if hit is not None:
            fact_hits.append(1.0 if hit else 0.0)
        kept_counts.append(len(top))

    refusals: list[float] = []
    for outcome in unanswerable:
        kept = apply_threshold(outcome.ranked, threshold)[:k]
        refusals.append(1.0 if not kept else 0.0)
        kept_counts.append(len(kept))

    return BucketScores(
        k=k,
        threshold=threshold,
        n_queries=len(outcomes),
        doc_recall=_mean(recalls),
        chunk_precision=_mean(precisions),
        mrr=_mean(rrs),
        ndcg=_mean(ndcgs),
        fact_hit=_mean(fact_hits) if fact_hits else None,
        refusal_accuracy=_mean(refusals) if refusals else None,
        avg_kept=_mean(kept_counts),
    )


def sweep_thresholds(
    outcomes: Sequence[QueryOutcome],
    thresholds: Sequence[float],
    k: int,
) -> list[BucketScores]:
    """阈值扫描：同一批题，只改 MIN_SIMILARITY_THRESHOLD 对应的筛选值"""
    return [score_bucket(outcomes, k, t) for t in thresholds]


def recommend_threshold(
    rows: Sequence[BucketScores],
    min_answerable_fact_hit: float = 0.85,
) -> Optional[float]:
    """
    在「保住召回」的前提下推荐最高阈值。

    规则：在 fact_hit 不低于给定下限的行里，取阈值最大的一行。
    若没有任何一行达标，返回 fact_hit 最高的那一行（说明阈值区间整体偏严）。
    """
    usable = [r for r in rows if r.fact_hit is not None]
    if not usable:
        return None
    ok = [r for r in usable if r.fact_hit >= min_answerable_fact_hit]
    if ok:
        return max(ok, key=lambda r: r.threshold).threshold
    return max(usable, key=lambda r: (r.fact_hit or 0.0, -r.threshold)).threshold


def percentile(values: Sequence[float], pct: float) -> float:
    """线性插值分位数（用于报告里展示分数分布）"""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct / 100.0
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return ordered[int(pos)]
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)
