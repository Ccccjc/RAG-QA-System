"""评估入口（CLI）

用法
----
    cd backend

    # 1) 只校验题集与语料是否自洽（不建索引、不调模型，最快）
    python -m evals.run_eval --validate-only

    # 2) 完整评估：建索引 → 多配置检索 → 阈值扫描 → 出报告
    python -m evals.run_eval

    # 3) 复用已有索引（语料没变时更快）
    python -m evals.run_eval --no-rebuild

    # 4) 加上 LLM 重排对照（会真实调用模型，逐题一次）
    python -m evals.run_eval --rerank

    # 5) 换成自己的语料
    python -m evals.run_eval --corpus-dir /path/to/your/docs

产物（默认写入 evals/reports/）：
    eval_report.json / eval_report.md / eval_report.html
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

# 允许 `python -m evals.run_eval` 与 `python backend/evals/run_eval.py` 两种调用方式
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from evals import dataset as dataset_mod  # noqa: E402
from evals import harness, report  # noqa: E402
from evals.metrics import (  # noqa: E402
    QueryOutcome,
    apply_threshold,
    fact_hit_at_k,
    recall_at_k,
    recommend_threshold,
    score_bucket,
    sweep_thresholds,
)

DEFAULT_KS = (1, 3, 5, 10)
DEFAULT_SWEEP = tuple(round(0.05 * i, 2) for i in range(15))  # 0.00 … 0.70


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run_eval",
        description="RAG 检索效果评估（复用线上检索/重排/切分实现）",
    )
    parser.add_argument("--corpus-dir", default=str(harness.DEFAULT_CORPUS_DIR),
                        help="语料目录（默认 evals/corpus）")
    parser.add_argument("--dataset", default=str(dataset_mod.DEFAULT_DATASET),
                        help="题集 JSONL（默认 evals/datasets/qa_seed.jsonl）")
    parser.add_argument("--persist-dir", default=str(harness.DEFAULT_PERSIST_DIR),
                        help="评估索引目录（默认 evals/.index，与线上向量库隔离）")
    parser.add_argument("--collection", default=harness.DEFAULT_COLLECTION,
                        help="评估用 collection 名（默认 rag_eval）")
    parser.add_argument("--out-dir", default="evals/reports", help="报告输出目录")
    parser.add_argument("--ks", default=",".join(str(k) for k in DEFAULT_KS),
                        help="要评估的 K 值，逗号分隔")
    parser.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_SWEEP),
                        help="阈值扫描点，逗号分隔")
    parser.add_argument("--primary-k", type=int, default=5, help="主口径 K（默认 5）")
    parser.add_argument("--min-fact-hit", type=float, default=0.85,
                        help="推荐阈值时要求的最低事实命中率（默认 0.85）")
    parser.add_argument("--rerank", action="store_true",
                        help="加入 LLM 重排对照（会真实调用模型）")
    parser.add_argument("--no-rebuild", action="store_true",
                        help="复用已有评估索引，不重建")
    parser.add_argument("--validate-only", action="store_true",
                        help="只校验题集与语料，不建索引")
    parser.add_argument("--allow-no-answer", action="store_true",
                        help="题集里有越界题时也继续（默认继续，此参数保留作显式声明）")
    return parser.parse_args(argv)


def _parse_floats(raw: str) -> tuple[float, ...]:
    return tuple(sorted({float(x) for x in raw.split(",") if x.strip()}))


def _parse_ints(raw: str) -> tuple[int, ...]:
    return tuple(sorted({int(x) for x in raw.split(",") if x.strip()}))


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    corpus_dir = Path(args.corpus_dir)
    dataset_path = Path(args.dataset)
    persist_dir = Path(args.persist_dir)
    ks = _parse_ints(args.ks)
    thresholds = _parse_floats(args.thresholds)

    # ---------- 1. 语料与题集 ----------
    print(f"[1/5] 读取语料 {corpus_dir.resolve()}")
    documents = harness.load_corpus_documents(corpus_dir)
    corpus_texts = harness.load_corpus_texts(corpus_dir)
    print(f"      文档 {len(documents)} 篇")

    truths = dataset_mod.load_dataset(dataset_path)
    issues = dataset_mod.validate_dataset(truths, corpus_texts)
    errors, warnings = dataset_mod.summarize_issues(issues)
    print(
        f"[2/5] 题集 {len(truths)} 题"
        f"（可答 {sum(1 for t in truths if t.is_answerable)} / "
        f"越界 {sum(1 for t in truths if not t.is_answerable)}）"
        f"，校验：{errors} error / {warnings} warning"
    )
    for issue in issues:
        print(f"      {issue}")

    if args.validate_only:
        print("\n--validate-only：仅校验，未建立索引。")
        return 1 if errors else 0

    if errors and not args.allow_no_answer:
        print("\n题集存在 error，评估结果不可信。修正后重跑。")
        return 1

    # ---------- 2. 索引 ----------
    chunks = harness.chunk_documents(documents)
    print(f"[3/5] 切分得到 {len(chunks)} 个 chunk")
    print(f"      建索引（--no-rebuild 复用，--rebuild 先清空）")

    # ---------- 3. 检索 ----------
    rebuild = not args.no_rebuild
    store = (
        harness.build_index(chunks, persist_dir, args.collection)
        if rebuild
        else harness.open_index(persist_dir, args.collection)
    )
    env = harness.describe_environment(corpus_dir, dataset_path, store)
    print(
        f"      索引向量数 {env['vector_count']}，"
        f"embedding={env['embedding_provider']}/{env['embedding_model']}"
        f"{' [MOCK]' if env['embedding_is_mock'] else ''}"
    )

    top_k = max(ks + (args.primary_k,))

    # 语料覆盖度提示
    # 若 top_k 已接近索引总量（例如 16 个 chunk 里取 10 个），召回类指标会明显虚高，
    # 那样的数字写进简历会在被追问时站不住。这里主动把它标出来。
    if env["vector_count"] > 0:
        coverage = top_k / env["vector_count"]
        if coverage > 0.3:
            message = (
                "语料偏小：top_k=" + str(top_k) + " 已占索引向量数 "
                + str(env["vector_count"]) + " 的 " + format(coverage, ".0%")
                + "，召回类指标会虚高，请不要直接把这组数字写进简历。"
            )
            issues.append(dataset_mod.DatasetIssue("corpus", "warning", message))
            print("      [warn] " + message)

    # ---------- 4. 多配置对比 ----------
    print(f"[4/5] 跑检索（top_k={top_k}，K={list(ks)}）")
    plans: list[dict] = [
        {"name": "similarity + 内容去重", "strategy": "similarity", "dedup": True, "rerank": False},
        {"name": "MMR + 内容去重", "strategy": "mmr", "dedup": True, "rerank": False},
        {"name": "similarity + 不开启去重", "strategy": "similarity", "dedup": False, "rerank": False},
    ]
    if args.rerank:
        plans.append(
            {"name": "similarity + LLM 重排", "strategy": "similarity", "dedup": True, "rerank": True}
        )

    comparisons: list[dict] = []
    outcomes_by_name: dict[str, list[QueryOutcome]] = {}

    for plan in plans:
        outcomes = harness.run_retrieval(
            store, truths, top_k, strategy=plan["strategy"], dedup=plan["dedup"]
        )
        if plan["rerank"]:
            print(f"      · {plan['name']}：调用 LLM 重排…")
            outcomes = asyncio.run(harness.run_rerank(outcomes))
        outcomes_by_name[plan["name"]] = outcomes

        metrics = {
            str(k): score_bucket(outcomes, k, threshold=0.0).as_dict() for k in ks
        }
        comparisons.append({"name": plan["name"], "metrics": metrics})
        print(f"      · {plan['name']} 完成")

    # ---------- 5. 阈值扫描 ----------
    primary_name = plans[0]["name"]
    primary = outcomes_by_name[primary_name]
    current_threshold = (
        env["min_similarity_threshold_mock"]
        if env["embedding_is_mock"]
        else env["min_similarity_threshold"]
    )
    sweep_points = tuple(sorted(set(thresholds) | {round(current_threshold, 2)}))
    rows = sweep_thresholds(primary, sweep_points, args.primary_k)
    recommended = recommend_threshold(rows, args.min_fact_hit)

    sweeps = [
        {
            "name": primary_name,
            "k": args.primary_k,
            "current_threshold": current_threshold,
            "min_fact_hit": args.min_fact_hit,
            "recommended_threshold": recommended,
            "rows": [r.as_dict() for r in rows],
        }
    ]

    details = _build_details(primary, args.primary_k, current_threshold)

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": env,
        "dataset": {
            "total": len(truths),
            "answerable": sum(1 for t in truths if t.is_answerable),
            "no_answer": sum(1 for t in truths if not t.is_answerable),
            "categories": _category_counts(truths),
            "corpus_dir": str(corpus_dir),
            "dataset": str(dataset_path),
        },
        "issues": [str(i) for i in issues],
        "comparisons": comparisons,
        "sweeps": sweeps,
        "details": details,
    }

    # ---------- 输出 ----------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "eval_report.md"
    html_path = out_dir / "eval_report.html"

    json_path.write_text(report.to_json(payload), encoding="utf-8")
    md_path.write_text(report.to_markdown(payload), encoding="utf-8")
    html_path.write_text(report.to_html(payload), encoding="utf-8")

    print(f"[5/5] 报告已写入：")
    for path in (json_path, md_path, html_path):
        print(f"      {path.resolve()}")

    _print_summary(payload)
    return 1 if errors else 0


def _build_details(
    outcomes: Sequence[QueryOutcome], k: int, threshold: float
) -> list[dict]:
    """
    逐题明细

    ``hit`` 的含义随题型变化：
    - 可答题：相关文档是否进入 top-k（召回成功）
    - 越界题：是否被正确拒答（top-k 为空）
    """
    rows: list[dict] = []
    for outcome in outcomes:
        kept = apply_threshold(outcome.ranked, threshold)[:k]
        truth = outcome.truth
        top1 = outcome.ranked[0] if outcome.ranked else None

        if truth.is_answerable:
            hit = recall_at_k(kept, truth.relevant_docs, k) > 0
            fact = fact_hit_at_k(kept, truth.expected_facts, k, truth.fact_mode)
        else:
            hit = not kept
            fact = None

        rows.append(
            {
                "qid": truth.qid,
                "question": truth.question,
                "category": truth.category,
                "top1_doc": top1.doc_name if top1 else None,
                "top1_score": round(top1.score, 4) if top1 else None,
                "hit": bool(hit),
                "fact_hit": fact,
            }
        )
    return rows


def _category_counts(truths) -> dict[str, int]:
    counts: dict[str, int] = {}
    for truth in truths:
        counts[truth.category] = counts.get(truth.category, 0) + 1
    return counts


def _print_summary(payload: dict) -> None:
    print()
    print("=" * 72)
    print(f"环境：{payload['environment']['embedding_provider']}"
          f"/{payload['environment']['embedding_model']}"
          f"{' [MOCK 词法向量]' if payload['environment']['embedding_is_mock'] else ''}")
    for block in payload["comparisons"]:
        scores = block["metrics"].get("5") or next(iter(block["metrics"].values()))
        print(
            f"{block['name']:<26} K=5 召回 {_p(scores['doc_recall'])}  事实命中 {_p(scores['fact_hit'])}"
            f"  拒答准确 {_p(scores['refusal_accuracy'])}  MRR {scores['mrr']}"
        )
    sweep = payload["sweeps"][0]
    print("-" * 72)
    print(f"阈值扫描（K={sweep['k']}，当前阈值 {sweep['current_threshold']:.2f}）")
    for row in sweep["rows"]:
        print(
            f"  t={row['threshold']:.2f}  召回 {_p(row['doc_recall'])}"
            f"  事实命中 {_p(row['fact_hit'])}  拒答准确 {_p(row['refusal_accuracy'])}"
            f"  平均入上下文 {row['avg_kept']}"
        )
    print("-" * 72)
    print(f"推荐阈值：{sweep['recommended_threshold']}")
    print("=" * 72)


def _p(value) -> str:
    return "  —  " if value is None else f"{value * 100:5.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())
