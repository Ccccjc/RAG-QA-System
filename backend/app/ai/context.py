"""
上下文预算（Context Budget）
============================

把「按字符预算裁剪注入内容」这一件事收敛到一处，供 RAGChain 与 ReActAgent
共用。三处预算的动机一致：**模型窗口和 token 成本是被注入内容的函数，
而不是调用次数的函数**——不设闸门，检索片段、对话历史、推理过程三者中
任意一个都能单独撑爆窗口。

提供两个原语：
- ``format_history``  把对话历史格式化为受预算约束的文本（保留最近若干条）
- ``truncate_keep_tail``  对长文本保留尾部（最近的推理步骤比最早的更重要）
"""
from __future__ import annotations


def select_history_within_budget(history: list[dict], max_chars: int) -> list[dict]:
    """
    从对话历史中按字符预算挑选消息（保留最近的若干条）

    从最近的消息往前累计，一旦超预算就停止，因此丢弃的一定是最旧的消息；
    返回结果恢复为时间正序。文本协议用它渲染字符串，原生工具调用协议用它
    构造消息序列——两条路径共用同一套预算规则，行为才一致。

    Args:
        history: ``[{"role": "user"/"assistant", "content": ...}, ...]``
        max_chars: 字符预算上限
    """
    if not history:
        return []

    kept: list[dict] = []
    used = 0
    for msg in reversed(history):
        line = _render_line(msg)
        # 至少保留一条，避免单条超长消息把历史清空
        if kept and used + len(line) > max_chars:
            break
        kept.append(msg)
        used += len(line)

    kept.reverse()
    return kept


def format_history(history: list[dict], max_chars: int) -> str:
    """
    把对话历史格式化为受字符预算约束的文本（不含标题前缀）

    空历史返回空串。
    """
    return "\n".join(
        _render_line(msg)
        for msg in select_history_within_budget(history, max_chars)
    )


def _render_line(msg: dict) -> str:
    """把一条消息渲染成「角色: 内容」的形式"""
    role = "用户" if msg.get("role") == "user" else "助手"
    return f"{role}: {msg.get('content', '')}"


def truncate_keep_tail(
    text: str,
    max_chars: int,
    marker: str = "……（早期内容已省略）\n",
) -> str:
    """
    超长文本保留尾部，并在头部加上省略标记

    对于对话历史和推理过程，「最近发生了什么」比「最早说了什么」更重要，
    因此保留尾部而不是头部。
    """
    if len(text) <= max_chars:
        return text
    return marker + text[-max_chars:]
