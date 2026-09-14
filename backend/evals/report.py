"""报告层（Report Layer）

同一份结果输出三种形态：

- ``.json``  机器可读，便于跨版本对比与画图
- ``.md``    人读，适合直接贴进 README / 面试文档
- ``.html``  自包含（内联 SVG，无外部依赖），可直接进 README 截图或作品集

图表的唯一目的：把「阈值该定在多少」这个争论变成两条可观察的曲线——
调高阈值，越界问题的拒答准确率上升，但可答题的事实命中率下降。
两条线的交叉区间就是有据可依的取值来源。

实现约定：HTML 片段一律用字符串拼接构造，不在 f-string 的表达式里写字符串
字面量。既避免引号嵌套带来的可读性问题，也便于逐段做单测。
"""
from __future__ import annotations

import html
import json
from typing import Optional, Sequence

# --------------------------------------------------------------------------- #
# 配色（浅色底）
# --------------------------------------------------------------------------- #
_C = {
    "fact": "#A32D2D",       # 可答题 · 事实命中率
    "recall": "#185FA5",     # 可答题 · 文档召回率
    "refusal": "#3B6D11",    # 越界题 · 拒答准确率
    "grid": "#D3D1C7",
    "muted": "#5F5E5A",
    "text": "#2C2C2A",
    "marker": "#BA7517",
}

_SERIES = [
    ("fact_hit", "可答题 · 事实命中率", _C["fact"]),
    ("doc_recall", "可答题 · 文档召回率", _C["recall"]),
    ("refusal_accuracy", "越界题 · 拒答准确率", _C["refusal"]),
]

_YES = "\u662f"
_NO = "\u5426"
_DASH = "\u2014"
_FONT = "system-ui,-apple-system,'Segoe UI','Microsoft YaHei',sans-serif"


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
def _pct(value: Optional[float]) -> str:
    return _DASH if value is None else format(value * 100, ".1f") + "%"


def _num(value: Optional[float]) -> str:
    return _DASH if value is None else format(value, ".4f")


def _td(value, cls: str = "") -> str:
    attr = ' class="' + cls + '"' if cls else ""
    return "<td" + attr + ">" + str(value) + "</td>"


def _th(value, cls: str = "") -> str:
    attr = ' class="' + cls + '"' if cls else ""
    return "<th" + attr + ">" + str(value) + "</th>"


def _span(text: str, cls: str) -> str:
    if not cls:
        return text
    return '<span class="' + cls + '">' + text + "</span>"


def _table(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    num_cols: Sequence[int] = (),
) -> str:
    """构造一张表格；num_cols 指定需要右对齐的列下标"""
    num = set(num_cols)
    parts = ["<table><thead><tr>"]
    for i, title in enumerate(header):
        parts.append(_th(title, "num" if i in num else ""))
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for i, value in enumerate(row):
            parts.append(_td(value, "num" if i in num else ""))
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# 阈值曲线（内联 SVG）
# --------------------------------------------------------------------------- #
def sweep_chart_svg(rows: Sequence[dict], recommended: Optional[float]) -> str:
    """把阈值扫描结果画成折线图（x = 阈值，y = 指标）"""
    if not rows:
        return "<p>无扫描数据</p>"

    width, height = 680, 330
    left, right, top, bottom = 60, 24, 42, 48
    plot_w = width - left - right
    plot_h = height - top - bottom

    thresholds = [r["threshold"] for r in rows]
    x_min, x_max = min(thresholds), max(thresholds)
    if x_max <= x_min:
        x_max = x_min + 0.1

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        value = max(0.0, min(1.0, value))
        return top + (1.0 - value) * plot_h

    parts: list[str] = [
        '<svg viewBox="0 0 ' + str(width) + " " + str(height) + '" width="100%" '
        'role="img" xmlns="http://www.w3.org/2000/svg">',
        "<title>相似度阈值扫描曲线</title>",
        "<desc>随相似度阈值升高，可答题的事实命中率下降，越界问题的拒答准确率上升。</desc>",
        '<g style="font-family:' + _FONT + '">',
    ]

    # y 轴刻度与横向网格
    for step in range(0, 6):
        value = step / 5
        y = sy(value)
        parts.append(
            '<line x1="' + str(left) + '" y1="' + format(y, ".1f")
            + '" x2="' + str(width - right) + '" y2="' + format(y, ".1f")
            + '" stroke="' + _C["grid"] + '" stroke-width="0.5"/>'
        )
        parts.append(
            '<text x="' + str(left - 8) + '" y="' + format(y + 4, ".1f")
            + '" font-size="11" fill="' + _C["muted"] + '" text-anchor="end">'
            + str(int(value * 100)) + "%</text>"
        )

    # x 轴刻度
    for index, row in enumerate(rows):
        x = sx(row["threshold"])
        if index:
            parts.append(
                '<line x1="' + format(x, ".1f") + '" y1="' + str(top)
                + '" x2="' + format(x, ".1f") + '" y2="' + str(top + plot_h)
                + '" stroke="' + _C["grid"] + '" stroke-width="0.5" opacity="0.45"/>'
            )
        parts.append(
            '<text x="' + format(x, ".1f") + '" y="' + str(top + plot_h + 17)
            + '" font-size="11" fill="' + _C["muted"] + '" text-anchor="middle">'
            + format(row["threshold"], ".2f") + "</text>"
        )
    parts.append(
        '<text x="' + format(left + plot_w / 2, ".1f") + '" y="' + str(height - 8)
        + '" font-size="11" fill="' + _C["muted"] + '" text-anchor="middle">'
        + "MIN_SIMILARITY_THRESHOLD</text>"
    )

    # 推荐阈值竖线
    if recommended is not None:
        x = sx(recommended)
        parts.append(
            '<line x1="' + format(x, ".1f") + '" y1="' + str(top)
            + '" x2="' + format(x, ".1f") + '" y2="' + str(top + plot_h)
            + '" stroke="' + _C["marker"] + '" stroke-width="1" stroke-dasharray="4 3"/>'
        )
        parts.append(
            '<text x="' + format(x + 4, ".1f") + '" y="' + str(top - 8)
            + '" font-size="11" fill="' + _C["marker"] + '">'
            + "推荐 " + format(recommended, ".2f") + "</text>"
        )

    # 折线
    for key, label, color in _SERIES:
        points = [
            (sx(r["threshold"]), sy(r[key])) for r in rows if r.get(key) is not None
        ]
        if not points:
            continue
        path = " ".join(
            ("M" if i == 0 else "L") + format(x, ".1f") + " " + format(y, ".1f")
            for i, (x, y) in enumerate(points)
        )
        parts.append(
            '<path d="' + path + '" fill="none" stroke="' + color
            + '" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for x, y in points:
            parts.append(
                '<circle cx="' + format(x, ".1f") + '" cy="' + format(y, ".1f")
                + '" r="2.5" fill="' + color + '"/>'
            )

    # 图例
    lx = left
    for _, label, color in _SERIES:
        parts.append(
            '<rect x="' + format(lx, ".1f") + '" y="14" width="10" height="2.5" fill="'
            + color + '"/>'
        )
        parts.append(
            '<text x="' + format(lx + 15, ".1f") + '" y="20" font-size="11" fill="'
            + _C["text"] + '">' + html.escape(label) + "</text>"
        )
        lx += 20 + len(label) * 11.5

    parts.append("</g></svg>")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# JSON / Markdown
# --------------------------------------------------------------------------- #
def to_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def to_markdown(payload: dict) -> str:
    env = payload["environment"]
    data = payload["dataset"]
    lines: list[str] = []

    lines.append("# RAG 检索效果评估报告")
    lines.append("")
    lines.append("> 生成时间：" + payload["generated_at"])
    lines.append("")

    lines.append("## 一、实验条件")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append(
        "| LLM | `" + str(env["llm_provider"]) + "` / `" + str(env["llm_model"]) + "` |"
    )
    emb = "`" + str(env["embedding_provider"]) + "` / `" + str(env["embedding_model"]) + "`"
    if env["embedding_is_mock"]:
        emb += "（**Mock 词法向量，量纲与真实 Embedding 不可比**）"
    lines.append("| Embedding | " + emb + " |")
    lines.append(
        "| 切分 | chunk_size=" + str(env["chunk_size"])
        + ", overlap=" + str(env["chunk_overlap"]) + " |"
    )
    lines.append(
        "| 检索策略 | `" + str(env["retrieval_strategy"]) + "`，内容去重="
        + str(env["enable_context_dedup"]) + " |"
    )
    lines.append("| 重排策略 | `" + str(env["rerank_strategy"]) + "` |")
    lines.append("| 索引向量数 | " + str(env["vector_count"]) + " |")
    lines.append(
        "| 题集 | " + str(data["total"]) + " 题（可答 " + str(data["answerable"])
        + " / 越界 " + str(data["no_answer"]) + "） |"
    )
    lines.append("")

    if payload.get("issues"):
        lines.append("## 二、题集校验")
        lines.append("")
        for issue in payload["issues"]:
            lines.append("- " + issue)
        lines.append("")

    lines.append("## 三、配置对比（各 K 值）")
    lines.append("")
    for block in payload["comparisons"]:
        lines.append("### " + block["name"])
        lines.append("")
        lines.append(
            "| K | 文档召回率 | chunk 精确率 | MRR | nDCG | 事实命中率 | 拒答准确率 | 平均入上下文 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for k, scores in block["metrics"].items():
            lines.append(
                "| " + str(k) + " | " + _pct(scores["doc_recall"])
                + " | " + _pct(scores["chunk_precision"])
                + " | " + _num(scores["mrr"])
                + " | " + _num(scores["ndcg"])
                + " | " + _pct(scores["fact_hit"])
                + " | " + _pct(scores["refusal_accuracy"])
                + " | " + _num(scores["avg_kept"]) + " |"
            )
        lines.append("")

    for sweep in payload["sweeps"]:
        lines.append("## 四、阈值扫描 · " + sweep["name"] + "（K=" + str(sweep["k"]) + "）")
        lines.append("")
        lines.append("| 阈值 | 文档召回率 | 事实命中率 | 拒答准确率 | 平均入上下文 |")
        lines.append("|---|---|---|---|---|")
        for row in sweep["rows"]:
            lines.append(
                "| " + format(row["threshold"], ".2f")
                + " | " + _pct(row["doc_recall"])
                + " | " + _pct(row["fact_hit"])
                + " | " + _pct(row["refusal_accuracy"])
                + " | " + _num(row["avg_kept"]) + " |"
            )
        lines.append("")
        recommended = sweep.get("recommended_threshold")
        if recommended is not None:
            lines.append(
                "- **推荐阈值：" + format(recommended, ".2f") + "**（当前配置 "
                + format(sweep["current_threshold"], ".2f") + "）"
            )
            lines.append(
                "- 判据：在事实命中率不低于 " + format(sweep["min_fact_hit"], ".0%")
                + " 的前提下取最高阈值，同时兼顾越界问题的拒答准确率。"
            )
        lines.append("")

    lines.append("## 五、逐题明细（主配置）")
    lines.append("")
    lines.append("| 题号 | 问题 | 类别 | Top-1 文档 | 分数 | 命中 | 事实命中 |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in payload["details"]:
        fact = row["fact_hit"]
        if fact is None:
            fact_mark = _DASH
        else:
            fact_mark = _YES if fact else _NO
        lines.append(
            "| " + str(row["qid"])
            + " | " + str(row["question"])
            + " | " + str(row["category"])
            + " | " + str(row["top1_doc"] or _DASH)
            + " | " + _num(row["top1_score"])
            + " | " + (_YES if row["hit"] else _NO)
            + " | " + fact_mark + " |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "> 复现方式：`cd backend && python -m evals.run_eval`"
        "（加 `--corpus-dir` 可换成自己的语料）"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
_STYLE = (
    "body{font-family:system-ui,-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;"
    "max-width:900px;margin:0 auto;padding:32px 20px 64px;color:#2C2C2A;background:#fff;line-height:1.65}"
    "h1{font-size:22px;font-weight:600;margin:0 0 4px}"
    "h2{font-size:16px;font-weight:600;margin:36px 0 12px}"
    "h3{font-size:14px;font-weight:600;margin:24px 0 8px;color:#444441}"
    ".sub{color:#5F5E5A;font-size:13px;margin-bottom:24px}"
    ".cards{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:8px}"
    ".card{flex:1 1 160px;border:1px solid #D3D1C7;border-radius:12px;padding:12px 14px;background:#F1EFE8}"
    ".card .k{font-size:12px;color:#5F5E5A}"
    ".card .v{font-size:17px;font-weight:600;margin-top:2px}"
    "table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}"
    "th,td{border-bottom:1px solid #E5E3DC;padding:7px 8px;text-align:left;vertical-align:top}"
    "th{background:#F1EFE8;font-weight:600;white-space:nowrap}"
    "td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}"
    ".chart{border:1px solid #D3D1C7;border-radius:12px;padding:12px;background:#fff;margin:12px 0}"
    ".note{font-size:13px;color:#5F5E5A}"
    ".ok{color:#3B6D11}.bad{color:#A32D2D}"
    "code{background:#F1EFE8;padding:1px 5px;border-radius:4px;font-size:12px}"
    ".warn{border-left:3px solid #BA7517;background:#FAEEDA;padding:10px 14px;"
    "border-radius:8px;font-size:13px;margin:12px 0}"
    "details{margin-top:12px}summary{cursor:pointer;font-size:13px;color:#5F5E5A}"
)


def to_html(payload: dict) -> str:
    env = payload["environment"]
    data = payload["dataset"]
    body: list[str] = []

    body.append("<!DOCTYPE html>")
    body.append('<html lang="zh-CN"><head><meta charset="utf-8">')
    body.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
    body.append("<title>RAG 检索效果评估报告</title>")
    body.append("<style>" + _STYLE + "</style></head><body>")

    body.append("<h1>RAG 检索效果评估报告</h1>")
    body.append(
        '<div class="sub">生成时间 ' + html.escape(payload["generated_at"])
        + " ｜ 语料 <code>" + html.escape(data["corpus_dir"])
        + "</code> ｜ 题集 <code>" + html.escape(data["dataset"]) + "</code></div>"
    )

    cards = [
        ("索引向量数", str(env["vector_count"])),
        ("题集规模", str(data["total"]) + " 题"),
        ("Embedding", str(env["embedding_model"] or _DASH)),
        ("模式", "Mock 词法向量" if env["embedding_is_mock"] else "真实 Embedding"),
    ]
    body.append('<div class="cards">')
    for key, value in cards:
        body.append(
            '<div class="card"><div class="k">' + html.escape(key) + "</div>"
            '<div class="v">' + html.escape(value) + "</div></div>"
        )
    body.append("</div>")

    if env["embedding_is_mock"]:
        body.append(
            '<div class="warn">当前 Embedding 为 <b>Mock 词法向量</b>，'
            "相似度量纲与真实 Embedding 不同，绝对数值不具横向可比性；"
            "此处结论只用于验证评估链路本身。配置 API Key 后重跑即可得到可比数据。</div>"
        )

    if payload.get("issues"):
        body.append("<h2>题集校验</h2>")
        body.append('<ul class="note">')
        for issue in payload["issues"]:
            body.append("<li>" + html.escape(issue) + "</li>")
        body.append("</ul>")

    body.append("<h2>阈值扫描</h2>")
    for sweep in payload["sweeps"]:
        body.append(
            "<h3>" + html.escape(sweep["name"]) + "（K=" + str(sweep["k"]) + "）</h3>"
        )
        body.append(
            '<div class="chart">'
            + sweep_chart_svg(sweep["rows"], sweep.get("recommended_threshold"))
            + "</div>"
        )
        recommended = sweep.get("recommended_threshold")
        if recommended is not None:
            body.append(
                '<p class="note">推荐阈值 <b>' + format(recommended, ".2f") + "</b>"
                "（当前配置 " + format(sweep["current_threshold"], ".2f") + "）："
                "在事实命中率不低于 " + format(sweep["min_fact_hit"], ".0%")
                + " 的前提下取最高阈值。</p>"
            )
        rows = [
            [
                format(row["threshold"], ".2f"),
                _pct(row["doc_recall"]),
                _pct(row["fact_hit"]),
                _pct(row["refusal_accuracy"]),
                _num(row["avg_kept"]),
            ]
            for row in sweep["rows"]
        ]
        body.append(
            _table(
                ["阈值", "文档召回率", "事实命中率", "拒答准确率", "平均入上下文"],
                rows,
                num_cols=(1, 2, 3, 4),
            )
        )

    body.append("<h2>配置对比</h2>")
    for block in payload["comparisons"]:
        body.append("<h3>" + html.escape(block["name"]) + "</h3>")
        rows = []
        for k, scores in block["metrics"].items():
            rows.append(
                [
                    str(k),
                    _pct(scores["doc_recall"]),
                    _pct(scores["chunk_precision"]),
                    _num(scores["mrr"]),
                    _num(scores["ndcg"]),
                    _pct(scores["fact_hit"]),
                    _pct(scores["refusal_accuracy"]),
                ]
            )
        body.append(
            _table(
                ["K", "文档召回率", "chunk 精确率", "MRR", "nDCG", "事实命中率", "拒答准确率"],
                rows,
                num_cols=(0, 1, 2, 3, 4, 5, 6),
            )
        )

    body.append("<h2>逐题明细（主配置）</h2>")
    body.append("<details><summary>展开全部题目</summary>")
    rows = []
    for row in payload["details"]:
        fact = row["fact_hit"]
        if fact is None:
            fact_mark, fact_cls = _DASH, "note"
        else:
            fact_mark = _YES if fact else _NO
            fact_cls = "ok" if fact else "bad"
        rows.append(
            [
                html.escape(str(row["qid"])),
                html.escape(str(row["question"])),
                html.escape(str(row["category"])),
                html.escape(str(row["top1_doc"] or _DASH)),
                _num(row["top1_score"]),
                _span(_YES if row["hit"] else _NO, "ok" if row["hit"] else "bad"),
                _span(fact_mark, fact_cls),
            ]
        )
    body.append(
        _table(
            ["题号", "问题", "类别", "Top-1 文档", "分数", "命中", "事实命中"],
            rows,
            num_cols=(4,),
        )
    )
    body.append("</details>")

    body.append(
        '<p class="note" style="margin-top:32px">复现：'
        "<code>cd backend &amp;&amp; python -m evals.run_eval</code></p>"
    )
    body.append("</body></html>")
    return "".join(body)
