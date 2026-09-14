# RAG 检索效果评估（evals）

把「检索效果好不好」从主观判断变成可复现的数字：**指标 + 曲线 + 对照实验**。

不写这个包，简历上只能写「实现了 RAG 链路」；有了它，才能写
「Recall@1 75.5% / Recall@3 96.1%，并测出单一相似度阈值无法同时满足召回与拒答」。

## 快速开始

```bash
cd backend

# 1) 只校验题集与语料是否自洽（不建索引、不调模型）
python -m evals.run_eval --validate-only

# 2) 完整评估：建索引 → 多配置检索 → 阈值扫描 → 出报告
python -m evals.run_eval

# 3) 语料没变时复用已有索引，更快
python -m evals.run_eval --no-rebuild

# 4) 加上 LLM 重排对照（逐题真实调用模型）
python -m evals.run_eval --rerank

# 5) 换成自己的语料
python -m evals.run_eval --corpus-dir /path/to/your/docs
```

产物写到 `evals/reports/`：`eval_report.json`（机器读）、`eval_report.md`（人读）、
`eval_report.html`（带阈值曲线图，可直接截图进 README）。

## 目录结构

```
evals/
├── metrics.py      纯函数指标层（无 IO，可单测）
├── dataset.py      题集读写 + 自洽性校验
├── harness.py      语料 → 索引 → 检索 → 重排（复用线上实现）
├── report.py       JSON / Markdown / HTML（内联 SVG 曲线）
├── run_eval.py     CLI 入口
├── corpus/         评估语料（可替换成自己的文档目录）
├── datasets/       题集 JSONL
├── reports/        产物
└── .index/         评估专用向量索引（已 gitignore，与线上 vector_db 隔离）
```

## 指标口径

主口径是**文档级相关性**：一个 chunk 相关，当且仅当它来自 `relevant_docs` 里声明的文档。
这样把 `chunk_size` 从 500 调到 800，召回率不会跟着漂移——它衡量的是
「该找的资料有没有被找到」，而不是「切得够不够碎」。

| 指标 | 含义 | 关注点 |
|---|---|---|
| 文档召回率 Recall@K | 命中的相关文档 / 相关文档总数 | 该找的资料进上下文了吗 |
| chunk 精确率 Precision@K | top-K 中来自相关文档的 chunk 占比 | 上下文里有多少是噪声 |
| MRR@K | 首个相关结果的平均倒数排名 | 正确资料排得靠前吗 |
| nDCG@K | 二值相关性折损累积增益 | 排序整体质量 |
| **事实命中率** | top-K 上下文里是否出现「回答所需的事实片段」 | 最贴近「用户能不能得到答案」 |
| **拒答准确率** | 语料里本就没有答案的问题，是否被正确拒答 | 防幻觉能力 |

最后两个是这套评估的重点：前者管「别漏」，后者管「别编」，两者方向相反，
**它们的张力就是阈值该定在哪里的答案**。

## 阈值扫描怎么读

报告里那张图有三条线：

- 可答题 · 事实命中率（越高越好）
- 可答题 · 文档召回率（越高越好）
- 越界题 · 拒答准确率（越高越好）

横轴是 `MIN_SIMILARITY_THRESHOLD`。调高阈值，后两条反向变化；
如果可答题与越界题的分数分布重叠严重，两条线会在中间交叉，
说明**单一全局阈值无法同时满足两端**——这是在报告里讲「为什么还需要重排 /
二次判据」的最硬证据，比空谈「阈值调过」有说服力得多。

推荐阈值取「事实命中率不低于 `--min-fact-hit`（默认 0.85）时的最高阈值」，
可用 `--min-fact-hit` 调整这个偏好。

## 题集怎么写

一行一题 JSONL，`#` 开头的行是注释：

```json
{"qid":"q001","question":"一线城市出差的住宿报销标准是多少？","relevant_docs":["demo_handbook.txt"],"expected_facts":["500 元"],"category":"single_fact"}
{"qid":"n001","question":"星海科技的股票代码是多少？","expected_no_answer":true,"category":"no_answer"}
```

- `relevant_docs` 必须与语料目录下的**文件名完全一致**
- `expected_facts` 必须是语料里**逐字存在**的片段，不要改写
- 跨文档、需要多个事实同时命中的题用 `"fact_mode":"all"`
- 语料里没有答案的问题标 `expected_no_answer: true`，用于衡量拒答准确率

题集写错比模型答错更隐蔽。`--validate-only` 会检查文件名、事实片段、
越界题是否误声明相关文档等，**改完题集先跑一次**。

## 语料说明与规模要求

`evals/corpus/` 里是**合成的演示语料**（虚构公司「星海科技」的制度文档），
用途是让评估链路与演示 Demo 有数据可跑，**不代表任何真实企业文档**。
换成自己的语料：`--corpus-dir`，或直接替换该目录内容后重跑。

**规模要求**：`top_k` 不应接近索引总量。若 `top_k` 超过索引向量数的 30%，
召回率会虚高，运行时会主动打印警告。经验值：**至少 100 个 chunk**
（约 30～50 篇 1000 字以上的文档），这时的 Recall@K 才值得写进简历。

## 设计取舍

- **复用线上实现**：切分用 `RecursiveTextSplitter`、检索用 `VectorRetriever`、
  重排用 `LLMReranker`。评估一份平行仿写的实现没有意义——要测的是会上线的那套。
- **索引隔离**：评估语料写进独立 collection，`--rebuild` 只重建评估索引，
  不会碰线上 `vector_db`。
- **一次检索、全阈值评估**：检索取 `top_k` 条不预设阈值，阈值在指标层作为
  自变量扫描。59 题 × 15 个阈值不必重跑 15 遍检索。
- **指标层纯函数**：数学边界由 `tests/test_eval_metrics.py` 锁定（36 项）。
