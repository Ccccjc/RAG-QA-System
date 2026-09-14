"""评估指标与题集校验的单元测试

指标层是纯函数，因此可以逐条锁死数学边界——这比「跑一遍看着差不多」可靠得多。
被锁定的关键性质：
1. 召回按**文档**去重（同一文档多个 chunk 只算一次命中）
2. 阈值过滤口径与 ChatService._select_contexts 一致（>=）
3. 越界题不参与召回类指标，只看拒答
4. fact_mode="all" 时缺任一事实即不算命中
5. 推荐阈值在「保住事实命中率」的前提下取最高值
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from evals import dataset as dataset_mod  # noqa: E402
from evals.metrics import (  # noqa: E402
    ChunkHit,
    GroundTruth,
    QueryOutcome,
    apply_threshold,
    fact_hit_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    recommend_threshold,
    score_bucket,
    sweep_thresholds,
    unique_docs,
)


def hit(doc: str, score: float, chunk_id: str = "", content: str = "") -> ChunkHit:
    return ChunkHit(
        chunk_id=chunk_id or (doc + "@" + format(score, ".2f")),
        doc_name=doc,
        score=score,
        content=content or (doc + " 正文"),
    )


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
class TestPrimitives:
    def test_unique_docs_keeps_first_order(self):
        ranked = [hit("a", 0.9), hit("b", 0.8), hit("a", 0.7)]
        assert unique_docs(ranked) == ["a", "b"]

    def test_apply_threshold_is_inclusive(self):
        ranked = [hit("a", 0.5), hit("b", 0.49), hit("c", 0.51)]
        kept = apply_threshold(ranked, 0.5)
        assert [h.doc_name for h in kept] == ["a", "c"]

    def test_apply_threshold_zero_keeps_everything(self):
        ranked = [hit("a", 0.0), hit("b", 0.0)]
        assert len(apply_threshold(ranked, 0.0)) == 2

    def test_percentile_interpolates(self):
        assert percentile([1.0, 2.0, 3.0], 50) == 2.0
        assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5

    def test_percentile_empty_is_nan(self):
        assert math.isnan(percentile([], 50))


# --------------------------------------------------------------------------- #
# 文档级召回
# --------------------------------------------------------------------------- #
class TestRecall:
    def test_single_relevant_at_rank_one(self):
        ranked = [hit("a", 0.9), hit("b", 0.8)]
        assert recall_at_k(ranked, ["a"], 5) == 1.0

    def test_two_relevant_only_one_retrieved(self):
        ranked = [hit("a", 0.9), hit("b", 0.8)]
        assert recall_at_k(ranked, ["a", "c"], 5) == pytest.approx(0.5)

    def test_same_doc_counts_once_even_with_many_chunks(self):
        ranked = [hit("a", 0.9), hit("a", 0.8), hit("a", 0.7)]
        # 相关文档只有 a 一篇，命中即 100%，不因 chunk 数放大
        assert recall_at_k(ranked, ["a", "b"], 3) == pytest.approx(0.5)

    def test_cutoff_excludes_late_relevant_doc(self):
        ranked = [hit("x", 0.9), hit("y", 0.8), hit("a", 0.7)]
        assert recall_at_k(ranked, ["a"], 2) == 0.0
        assert recall_at_k(ranked, ["a"], 3) == 1.0

    def test_empty_relevant_is_nan(self):
        assert math.isnan(recall_at_k([hit("a", 0.9)], [], 5))


class TestPrecisionAndRank:
    def test_precision_denominator_is_returned_count(self):
        ranked = [hit("a", 0.9), hit("b", 0.8)]
        # 只返回 2 条时，分母用 2 而不是 K=5
        assert precision_at_k(ranked, ["a"], 5) == pytest.approx(0.5)

    def test_precision_empty_is_zero(self):
        assert precision_at_k([], ["a"], 5) == 0.0

    def test_reciprocal_rank_uses_first_relevant_position(self):
        ranked = [hit("x", 0.9), hit("a", 0.8)]
        assert reciprocal_rank_at_k(ranked, ["a"], 5) == pytest.approx(0.5)

    def test_reciprocal_rank_zero_when_absent(self):
        assert reciprocal_rank_at_k([hit("x", 0.9)], ["a"], 5) == 0.0

    def test_ndcg_perfect_ranking_is_one(self):
        ranked = [hit("a", 0.9), hit("b", 0.8)]
        assert ndcg_at_k(ranked, ["a", "b"], 2) == pytest.approx(1.0)

    def test_ndcg_penalises_late_relevant(self):
        poor = [hit("x", 0.9), hit("y", 0.8), hit("a", 0.7)]
        assert 0.0 < ndcg_at_k(poor, ["a"], 3) < 1.0

    # ---- 回归：DCG 按 chunk 累加、IDCG 按文档数归一，会让 nDCG 超过 1 ----
    # 该缺陷曾使真实报告里出现 nDCG@10 = 1.37（规范化指标上限为 1.0），
    # 属于「虚高」，比没有指标更危险。下面几条锁死文档级口径。

    def test_ndcg_never_exceeds_one_with_duplicate_chunks(self):
        # 单个相关文档被切出 5 个 chunk 且全部排在前列 —— 修复前为 2.9485
        ranked = [hit("a", 0.9 - i * 0.1) for i in range(5)]
        ranked += [hit("z", 0.1 - i * 0.01) for i in range(5)]
        for k in (1, 3, 5, 10):
            assert ndcg_at_k(ranked, ["a"], k) <= 1.0 + 1e-9

    def test_ndcg_duplicate_chunks_earn_no_extra_credit(self):
        # 同一文档重复出现，不该比「只出现一次」拿到更高分
        once = [hit("a", 0.9)] + [hit("z", 0.8 - i * 0.1) for i in range(4)]
        many = [hit("a", 0.9), hit("a", 0.85), hit("a", 0.8)]
        many += [hit("z", 0.7), hit("z", 0.65)]
        assert ndcg_at_k(many, ["a"], 5) == pytest.approx(ndcg_at_k(once, ["a"], 5))

    def test_ndcg_doc_rank_uses_first_occurrence(self):
        # a 的首个 chunk 排在第 3 位（前面 2 条来自无关文档）→ 按文档级排名第 3
        ranked = [hit("x", 0.9), hit("y", 0.8), hit("a", 0.7)]
        assert ndcg_at_k(ranked, ["a"], 3) == pytest.approx(1.0 / math.log2(4))

    def test_ndcg_is_bounded_for_arbitrary_rankings(self):
        # 属性检查：任意排名下都必须落在 [0, 1]
        import random

        rng = random.Random(20260914)
        docs = ["a", "b", "c", "d"]
        for _ in range(300):
            ranked = [hit(rng.choice(docs), rng.random()) for _ in range(rng.randint(0, 12))]
            relevant = rng.sample(docs, rng.randint(1, len(docs)))
            for k in (1, 3, 5, 10):
                value = ndcg_at_k(ranked, relevant, k)
                assert 0.0 - 1e-9 <= value <= 1.0 + 1e-9, (ranked, relevant, k, value)

    def test_ndcg_is_one_when_all_relevant_docs_lead(self):
        ranked = [hit("a", 0.9), hit("b", 0.8), hit("z", 0.7)]
        assert ndcg_at_k(ranked, ["a", "b"], 3) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# 事实命中
# --------------------------------------------------------------------------- #
class TestFactHit:
    def test_any_mode_hits_on_first_match(self):
        ranked = [hit("a", 0.9, content="住宿上限 500 元")]
        assert fact_hit_at_k(ranked, ["500 元", "不存在"], 5, "any") is True

    def test_any_mode_misses(self):
        ranked = [hit("a", 0.9, content="无关内容")]
        assert fact_hit_at_k(ranked, ["500 元"], 5, "any") is False

    def test_all_mode_requires_every_fact(self):
        ranked = [hit("a", 0.9, content="500 元"), hit("b", 0.8, content="300 元")]
        assert fact_hit_at_k(ranked, ["500 元", "300 元"], 5, "all") is True
        assert fact_hit_at_k(ranked, ["500 元", "999 元"], 5, "all") is False

    def test_all_mode_requires_same_window(self):
        # 第二事实排在 cutoff 之外，all 模式应判为未命中
        ranked = [hit("a", 0.9, content="500 元"), hit("b", 0.8, content="300 元")]
        assert fact_hit_at_k(ranked, ["500 元", "300 元"], 1, "all") is False

    def test_no_facts_declared_returns_none(self):
        assert fact_hit_at_k([hit("a", 0.9)], [], 5) is None


# --------------------------------------------------------------------------- #
# 聚合
# --------------------------------------------------------------------------- #
def _truth(qid: str, docs=(), facts=(), mode="any", no_answer=False) -> GroundTruth:
    return GroundTruth(
        qid=qid,
        question="q-" + qid,
        relevant_docs=tuple(docs),
        expected_facts=tuple(facts),
        fact_mode=mode,
        expected_no_answer=no_answer,
    )


class TestScoreBucket:
    def test_refusal_accuracy_only_counts_no_answer_questions(self):
        outcomes = [
            QueryOutcome(_truth("a", ["a"], ["f1"]), [hit("a", 0.9, content="f1")]),
            QueryOutcome(_truth("n", no_answer=True), [hit("x", 0.1)]),
            QueryOutcome(_truth("n2", no_answer=True), []),
        ]
        scores = score_bucket(outcomes, k=5, threshold=0.2)
        # 两条越界题：一条被错误召回（0.1 < 0.2 已被阈值滤掉）→ 都正确拒答
        assert scores.refusal_accuracy == pytest.approx(1.0)
        assert scores.doc_recall == pytest.approx(1.0)

    def test_threshold_raises_refusal_but_can_cost_recall(self):
        outcomes = [
            QueryOutcome(_truth("a", ["a"], ["f1"]), [hit("a", 0.4, content="f1")]),
            QueryOutcome(_truth("n", no_answer=True), [hit("x", 0.45)]),
        ]
        low = score_bucket(outcomes, k=5, threshold=0.0)
        high = score_bucket(outcomes, k=5, threshold=0.5)

        assert low.fact_hit == pytest.approx(1.0)
        assert low.refusal_accuracy == pytest.approx(0.0)
        # 阈值抬到两条分数之上：越界题被正确拒答，但相关片段也一起被滤掉
        assert high.refusal_accuracy == pytest.approx(1.0)
        assert high.fact_hit == pytest.approx(0.0)

    def test_avg_kept_counts_both_buckets(self):
        outcomes = [
            QueryOutcome(_truth("a", ["a"], ["f1"]), [hit("a", 0.9), hit("b", 0.8)]),
            QueryOutcome(_truth("n", no_answer=True), [hit("x", 0.7)]),
        ]
        scores = score_bucket(outcomes, k=5, threshold=0.5)
        # 可答题剩 2 条、越界题剩 1 条 → (2 + 1) / 2 = 1.5
        assert scores.avg_kept == pytest.approx(1.5)

    def test_no_metrics_are_nan_free_when_buckets_empty(self):
        scores = score_bucket(
            [QueryOutcome(_truth("a", ["a"], ["f1"]), [hit("a", 0.9, content="f1")])],
            k=5,
        )
        assert scores.refusal_accuracy is None
        assert scores.fact_hit == pytest.approx(1.0)


class TestSweepAndRecommend:
    def test_sweep_preserves_threshold_order(self):
        outcomes = [
            QueryOutcome(_truth("a", ["a"], ["f1"]), [hit("a", 0.4, content="f1")])
        ]
        rows = sweep_thresholds(outcomes, [0.0, 0.2, 0.5], k=5)
        assert [r.threshold for r in rows] == [0.0, 0.2, 0.5]
        assert rows[-1].fact_hit == pytest.approx(0.0)

    def test_recommend_picks_highest_threshold_meeting_floor(self):
        outcomes = [
            QueryOutcome(_truth("a", ["a"], ["f1"]), [hit("a", 0.4, content="f1")]),
            QueryOutcome(_truth("n", no_answer=True), [hit("x", 0.3)]),
        ]
        rows = sweep_thresholds(outcomes, [0.0, 0.29, 0.5, 0.81], k=5)
        # 相关片段分数 0.4：阈值 0.29 仍保住事实命中，0.5 起就滤没了
        assert recommend_threshold(rows, min_answerable_fact_hit=0.85) == 0.29

    def test_recommend_falls_back_to_best_fact_hit(self):
        outcomes = [
            QueryOutcome(_truth("a", ["a"], ["f1"]), [hit("a", 0.1, content="f1")])
        ]
        rows = sweep_thresholds(outcomes, [0.0, 0.2], k=5)
        # 没有任何一行达到 0.85 下限 → 退回事实命中最好的那一行
        assert recommend_threshold(rows, min_answerable_fact_hit=0.85) == 0.0

    def test_recommend_none_when_no_fact_declared(self):
        outcomes = [QueryOutcome(_truth("a", ["a"]), [hit("a", 0.9)])]
        rows = sweep_thresholds(outcomes, [0.0], k=5)
        assert recommend_threshold(rows) is None


# --------------------------------------------------------------------------- #
# 题集校验
# --------------------------------------------------------------------------- #
class TestDatasetValidation:
    def test_clean_dataset_has_no_issues(self):
        corpus = {"d.txt": "住宿上限 500 元。"}
        truths = [_truth("q1", ["d.txt"], ["500 元"])]
        assert dataset_mod.validate_dataset(truths, corpus) == []

    def test_unknown_document_is_error(self):
        corpus = {"d.txt": "住宿上限 500 元。"}
        truths = [_truth("q1", ["nope.txt"], ["500 元"])]
        issues = dataset_mod.validate_dataset(truths, corpus)
        assert any(i.level == "error" and "未知文档" in i.message for i in issues)

    def test_fact_not_present_is_error(self):
        corpus = {"d.txt": "住宿上限 500 元。"}
        truths = [_truth("q1", ["d.txt"], ["999 元"])]
        issues = dataset_mod.validate_dataset(truths, corpus)
        assert any(i.level == "error" and "找不到" in i.message for i in issues)

    def test_fact_elsewhere_is_warning(self):
        corpus = {"a.txt": "住宿上限 500 元。", "b.txt": "复核：住宿上限 500 元。"}
        truths = [_truth("q1", ["a.txt"], ["500 元"])]
        issues = dataset_mod.validate_dataset(truths, corpus)
        assert any(i.level == "warning" and "b.txt" in i.message for i in issues)

    def test_no_answer_with_relevant_docs_is_error(self):
        corpus = {"d.txt": "x"}
        truth = GroundTruth(
            qid="n1", question="q", relevant_docs=("d.txt",), expected_no_answer=True
        )
        issues = dataset_mod.validate_dataset([truth], corpus)
        assert any(i.level == "error" and "语义矛盾" in i.message for i in issues)

    def test_duplicate_qid_is_error(self):
        corpus = {"d.txt": "住宿上限 500 元。"}
        truths = [
            _truth("q1", ["d.txt"], ["500 元"]),
            _truth("q1", ["d.txt"], ["500 元"]),
        ]
        issues = dataset_mod.validate_dataset(truths, corpus)
        assert any("qid 重复" in i.message for i in issues)

    def test_real_seed_dataset_is_consistent(self):
        """仓库自带的题集必须始终自洽：文件名、事实片段都不能写错"""
        corpus_dir = _BACKEND_ROOT / "evals" / "corpus"
        dataset_path = _BACKEND_ROOT / "evals" / "datasets" / "qa_seed.jsonl"
        if not corpus_dir.is_dir() or not dataset_path.is_file():
            pytest.skip("评估语料或题集不存在")

        from evals.harness import load_corpus_texts

        truths = dataset_mod.load_dataset(dataset_path)
        issues = dataset_mod.validate_dataset(truths, load_corpus_texts(corpus_dir))
        errors = [i for i in issues if i.level == "error"]
        assert not errors, "\n".join(str(i) for i in errors)
        assert len(truths) >= 40, "题集规模过小，指标会不稳定"
        assert any(not t.is_answerable for t in truths), "缺少越界题，无法衡量拒答准确率"
