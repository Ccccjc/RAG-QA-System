"""
Agent 状态（Typed State）
========================

把一次 Agent 推理的状态显式建模，而不是散落在局部变量里：

- ``steps``     每步 Thought/Action/Observation 的类型化记录。既是 API 返回给
                前端的逐帧详情，也是可序列化、可回放的推理轨迹。
- ``messages``  原生 function calling 的消息序列
                （system / user / assistant(tool_calls) / tool 结果）。
- ``prompt_chars``  累计注入的 prompt 字符数，作为 token 成本的代理指标。

为什么把 ``messages`` 提升为状态的一部分
--------------------------------------
原生工具调用本质是「多轮消息」模型：模型必须看到自己上一轮的 ``tool_calls``
以及随后 ``role="tool"`` 的结果，才能续上推理。这条消息序列**就是状态本身**，
应当被显式持有、可观测、可裁剪，而不是靠字符串拼接隐式维护。

与 MemoryManager 的分工
----------------------
- ``AgentState``  持有**单次请求内**的循环状态（步骤、消息序列、计量）。
- ``MemoryManager`` 持有**跨轮次**的情节记忆与工作记忆（推理轨迹文本）。
两者职责不同，不重叠：State 面向单次推理的过程，Memory 面向会话的延续。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.ai.agents.intent_classifier import IntentType


@dataclass
class AgentStep:
    """单步推理记录"""

    thought: str
    action: Optional[str]
    action_input: Optional[str]
    observation: Optional[str]
    is_final: bool = False


@dataclass
class AgentResult:
    """Agent 最终输出"""

    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    intent: str = "knowledge_query"
    total_steps: int = 0
    scratchpad: str = ""
    tool_calls: int = 0        # 工具调用次数（可观测）
    prompt_chars: int = 0      # 累计注入 prompt 字符数（token 成本代理指标）


@dataclass
class AgentState:
    """单次推理的可变状态"""

    question: str
    intent: IntentType = IntentType.KNOWLEDGE_QUERY
    steps: list[AgentStep] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    prompt_chars: int = 0

    @property
    def tool_call_count(self) -> int:
        """已发生的工具调用次数"""
        return sum(1 for step in self.steps if step.action)

    def append_step(self, step: AgentStep, prompt_chars: int = 0) -> None:
        """记录一步，并累加本次注入的 prompt 规模"""
        self.steps.append(step)
        self.prompt_chars += prompt_chars

    def to_result(self, answer: str, total_steps: int, scratchpad: str) -> AgentResult:
        """收敛为对外结果"""
        return AgentResult(
            answer=answer,
            steps=self.steps,
            intent=self.intent.value,
            total_steps=total_steps,
            scratchpad=scratchpad,
            tool_calls=self.tool_call_count,
            prompt_chars=self.prompt_chars,
        )
