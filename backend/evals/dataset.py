"""题集层（Dataset Layer）

题集用 JSONL 存放，一行一题，便于人工增删与版本控制（diff 可读）。

字段
----
qid               题号，唯一
question          用户问题原文
relevant_docs     答案所在文档名（必须与语料目录下的文件名完全一致）
expected_facts    回答该问题所必需的事实片段（用于事实命中率）
fact_mode         "any"（默认）| "all"（跨文档题需要全部命中）
expected_no_answer  True 表示语料里本就没有答案，正确行为是**拒答**
category          题型标签，用于分组看指标（single_fact / cross_doc / no_answer …）
note              备注（例如事实出自哪一节）

``validate_dataset`` 会把「expected_facts 在声明的文档里根本找不到」这类
题集自身的错误提前暴露出来——题集写错比模型答错更隐蔽，也更常见。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from evals.metrics import GroundTruth

DEFAULT_DATASET = Path("evals/datasets/qa_seed.jsonl")


@dataclass(frozen=True)
class DatasetIssue:
    """题集校验发现的问题"""

    qid: str
    level: str  # "error" | "warning"
    message: str

    def __str__(self) -> str:
        tag = "ERROR" if self.level == "error" else "WARN "
        return f"[{tag}] {self.qid}: {self.message}"


# --------------------------------------------------------------------------- #
# 读写
# --------------------------------------------------------------------------- #
def load_dataset(path: Path | str = DEFAULT_DATASET) -> list[GroundTruth]:
    """读取 JSONL 题集；跳过空行与以 # 开头的注释行"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"题集文件不存在: {path.resolve()}")

    truths: list[GroundTruth] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} 第 {lineno} 行不是合法 JSON: {exc}") from exc

        truths.append(
            GroundTruth(
                qid=str(item.get("qid") or f"L{lineno}"),
                question=item["question"],
                relevant_docs=tuple(item.get("relevant_docs") or ()),
                expected_facts=tuple(item.get("expected_facts") or ()),
                fact_mode=item.get("fact_mode", "any"),
                expected_no_answer=bool(item.get("expected_no_answer", False)),
                category=item.get("category", "single_fact"),
                note=item.get("note", ""),
            )
        )
    return truths


def save_dataset(truths: Iterable[GroundTruth], path: Path | str) -> None:
    """写回 JSONL（供 build_dataset 生成初始题集后落盘）"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for truth in truths:
        lines.append(
            json.dumps(
                {
                    "qid": truth.qid,
                    "question": truth.question,
                    "relevant_docs": list(truth.relevant_docs),
                    "expected_facts": list(truth.expected_facts),
                    "fact_mode": truth.fact_mode,
                    "expected_no_answer": truth.expected_no_answer,
                    "category": truth.category,
                    "note": truth.note,
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
def validate_dataset(
    truths: Sequence[GroundTruth],
    corpus_texts: dict[str, str],
) -> list[DatasetIssue]:
    """
    校验题集与语料是否自洽。

    重点检查「题集自己写错了」这一类问题：
    - 声明的文档在语料里不存在（文件名写错 → 该题永远不可能命中）
    - expected_facts 在声明的文档里找不到（事实写错 → 事实命中率恒为 0）
    - 越界题却声明了相关文档（语义矛盾）
    """
    issues: list[DatasetIssue] = []
    seen_ids: set[str] = set()
    known_docs = set(corpus_texts.keys())

    for truth in truths:
        qid = truth.qid
        if qid in seen_ids:
            issues.append(DatasetIssue(qid, "error", "qid 重复"))
        seen_ids.add(qid)

        if not truth.question.strip():
            issues.append(DatasetIssue(qid, "error", "question 为空"))

        if truth.expected_no_answer:
            if truth.relevant_docs:
                issues.append(
                    DatasetIssue(
                        qid, "error", "标记为越界题，却声明了 relevant_docs（语义矛盾）"
                    )
                )
            if truth.expected_facts:
                issues.append(
                    DatasetIssue(qid, "warning", "越界题一般不需要 expected_facts")
                )
            continue

        if not truth.relevant_docs:
            issues.append(
                DatasetIssue(qid, "error", "可答题缺少 relevant_docs（无法计算召回）")
            )
            continue

        for doc in truth.relevant_docs:
            if doc not in known_docs:
                issues.append(
                    DatasetIssue(qid, "error", f"relevant_docs 含未知文档「{doc}」")
                )

        if not truth.expected_facts:
            issues.append(
                DatasetIssue(qid, "warning", "未声明 expected_facts，事实命中率将不计入")
            )
            continue

        declared = [d for d in truth.relevant_docs if d in known_docs]
        for fact in truth.expected_facts:
            where = [d for d in declared if fact in corpus_texts.get(d, "")]
            if not where:
                issues.append(
                    DatasetIssue(
                        qid,
                        "error",
                        f"expected_facts「{fact}」在声明的文档里找不到（事实写错或文档写错）",
                    )
                )
                continue
            # 事实出现在未声明的文档里 → 相关文档清单可能不完整，召回会被低估
            elsewhere = [
                d
                for d, text in corpus_texts.items()
                if d not in truth.relevant_docs and fact in text
            ]
            if elsewhere:
                issues.append(
                    DatasetIssue(
                        qid,
                        "warning",
                        f"事实「{fact}」也出现在 {elsewhere}，"
                        f"但未列入 relevant_docs（相关文档清单可能不完整）",
                    )
                )

    return issues


def summarize_issues(issues: Sequence[DatasetIssue]) -> tuple[int, int]:
    """返回 (错误数, 警告数)"""
    errors = sum(1 for i in issues if i.level == "error")
    warnings = sum(1 for i in issues if i.level == "warning")
    return errors, warnings
