"""RAG 评估框架（Evaluation Harness）

为什么需要它
------------
「实现了 RAG 链路」不是可验证的结论，「检索召回率从 62% 提升到 89%」才是。
本包把检索质量的度量从「凭感觉调阈值」变成「有曲线、有对照、可复现」。

设计原则
--------
1. **复用真实代码路径**：切分用 `RecursiveTextSplitter`、检索用 `VectorRetriever`、
   重排用 `LLMReranker`——评估的是线上那套实现，而不是一份平行仿写。
2. **指标层纯函数化**（`metrics.py`）：不碰 IO、不碰网络，可直接单测，
   数学边界由 `tests/test_eval_metrics.py` 锁死。
3. **阈值是自变量**：把 `MIN_SIMILARITY_THRESHOLD` 从"魔法常数"变成可扫描的参数，
   同时观察「有用问题被拒答」与「越界问题未被拒答」两条曲线。
4. **结论落盘**：JSON（机器读）+ Markdown（人读）+ HTML（带图，可直接进 README）。

快速使用
--------
    cd backend
    python -m evals.run_eval --validate-only        # 只校验题集与语料是否自洽
    python -m evals.run_eval                        # 默认：构建索引 + 跑全套对比
    python -m evals.run_eval --no-rebuild           # 复用已有评估索引
    python -m evals.run_eval --corpus-dir /path/to/your/docs
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
