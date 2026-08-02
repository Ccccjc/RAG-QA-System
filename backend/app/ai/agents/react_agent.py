"""
ReAct Agent

实现 Reasoning + Acting 推理循环。
每一步循环：
  1. LLM 生成带格式的推理文本（Thought / Action / Action Input）
  2. 解析出动作名称和参数
  3. 调用对应工具获取观察结果（Observation）
  4. 将 Observation 拼回 scratchpad，进入下一步
  5. 若 LLM 输出 "最终回答"，退出循环

格式约定（中文，便于中文 LLM 更稳定遵循）：
──────────────────────────────────────
思考: ...
行动: 工具名称
行动输入: 参数值
观察: [由系统填入工具返回结果]
...
思考: 我现在有足够信息了
最终回答: ...
──────────────────────────────────────
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import AsyncGenerator, List, Optional

from app.ai.agents.intent_classifier import IntentClassifier, IntentType
from app.ai.agents.memory_manager import MemoryManager
from app.ai.llm_factory import BaseLLM
from app.ai.tools.tool_registry import ToolRegistry
from app.core.config import settings

logger = logging.getLogger(__name__)

# ── Prompt 模板 ─────────────────────────────────────────────────

_REACT_SYSTEM_PROMPT = """\
你是一个企业知识库智能助手，拥有以下工具：
{tools}

请严格按照以下格式逐步推理，每次只输出一步：
思考: <分析当前情况，判断下一步行动>
行动: <工具名称，必须是上面列出的工具之一>
行动输入: <传给工具的参数值>

当你获得足够信息时，输出：
思考: <最终分析>
最终回答: <完整、准确的回答>

规则：
1. 只使用工具列表中的工具
2. 行动输入只写参数值，不要写参数名
3. 如知识库无相关内容，如实告知用户
4. 每步只输出一个"行动"或一个"最终回答"

历史对话：
{history}

当前推理过程：
{scratchpad}

用户问题: {question}
"""

_FINAL_ANSWER_RE = re.compile(r"最终回答[:：]\s*(.+)", re.DOTALL)
_ACTION_RE = re.compile(r"行动[:：]\s*(\S+)")
_ACTION_INPUT_RE = re.compile(r"行动输入[:：]\s*(.+?)(?=\n思考|\n行动|\n最终回答|$)", re.DOTALL)


# ── 数据结构 ─────────────────────────────────────────────────────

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
    steps: List[AgentStep] = field(default_factory=list)
    intent: str = "knowledge_query"
    total_steps: int = 0
    scratchpad: str = ""


# ── ReActAgent ──────────────────────────────────────────────────

class ReActAgent:
    """
    ReAct Agent

    职责：
    - 接收用户问题
    - 先进行意图分类，非知识查询类直接返回
    - 执行 Thought-Action-Observation 推理循环
    - 通过 MemoryManager 管理三层记忆
    """

    def __init__(
        self,
        llm: BaseLLM,
        tool_registry: ToolRegistry,
        intent_classifier: IntentClassifier,
        memory_manager: MemoryManager,
        max_steps: int = None,
    ):
        self.llm = llm
        self.tools = tool_registry
        self.intent_classifier = intent_classifier
        self.memory = memory_manager
        self.max_steps = max_steps or settings.AGENT_MAX_STEPS

    # ── 主入口（非流式）─────────────────────────────────────────

    async def run(self, question: str) -> AgentResult:
        """执行完整推理，返回最终结果"""
        history = await self.memory.get_history()
        self.memory.reset_working_memory()

        # 意图分类
        intent_result = await self.intent_classifier.classify(question, history)
        logger.info("Intent: %s (%.2f) - %s", intent_result.intent, intent_result.confidence, intent_result.reason)

        # 非知识查询：直接返回，不走 ReAct 循环
        if intent_result.intent != IntentType.KNOWLEDGE_QUERY:
            reply = intent_result.suggested_reply or self._default_reply(intent_result.intent)
            self.memory.add_message("user", question)
            self.memory.add_message("assistant", reply)
            return AgentResult(
                answer=reply,
                intent=intent_result.intent.value,
                total_steps=0,
            )

        # ReAct 推理循环
        steps: List[AgentStep] = []
        for step_num in range(1, self.max_steps + 1):
            scratchpad = self.memory.get_scratchpad()
            history_text = self._format_history(history)

            prompt = _REACT_SYSTEM_PROMPT.format(
                tools=self.tools.get_tools_prompt(),
                history=history_text,
                scratchpad=scratchpad,
                question=question,
            )

            raw_output = await self.llm.ainvoke(prompt)
            logger.debug("Step %d raw output:\n%s", step_num, raw_output)

            # 检查是否得出最终答案
            final_match = _FINAL_ANSWER_RE.search(raw_output)
            if final_match:
                answer = final_match.group(1).strip()
                step = AgentStep(
                    thought=raw_output,
                    action=None,
                    action_input=None,
                    observation=None,
                    is_final=True,
                )
                steps.append(step)
                self.memory.append_step(raw_output)
                self.memory.add_message("user", question)
                self.memory.add_message("assistant", answer)
                return AgentResult(
                    answer=answer,
                    steps=steps,
                    intent=intent_result.intent.value,
                    total_steps=step_num,
                    scratchpad=self.memory.get_scratchpad(),
                )

            # 解析 Action
            action_match = _ACTION_RE.search(raw_output)
            action_input_match = _ACTION_INPUT_RE.search(raw_output)

            if not action_match:
                # LLM 未按格式输出，强制结束
                logger.warning("Step %d: no action found, forcing final answer", step_num)
                answer = raw_output.strip()
                self.memory.add_message("user", question)
                self.memory.add_message("assistant", answer)
                return AgentResult(
                    answer=answer,
                    steps=steps,
                    intent=intent_result.intent.value,
                    total_steps=step_num,
                    scratchpad=self.memory.get_scratchpad(),
                )

            action_name = action_match.group(1).strip()
            action_input = action_input_match.group(1).strip() if action_input_match else ""

            # 调用工具
            tool_result = await self.tools.acall(action_name, query=action_input)
            observation = str(tool_result)

            step = AgentStep(
                thought=raw_output,
                action=action_name,
                action_input=action_input,
                observation=observation,
            )
            steps.append(step)

            step_text = f"{raw_output}\n观察: {observation}"
            self.memory.append_step(step_text)

        # 超过最大步数，用 scratchpad 生成答案
        logger.warning("Max steps (%d) reached, generating forced answer", self.max_steps)
        forced_prompt = (
            f"以下是推理过程：\n{self.memory.get_scratchpad()}\n\n"
            f"请根据以上信息，对用户问题「{question}」给出最终回答："
        )
        answer = await self.llm.ainvoke(forced_prompt)
        self.memory.add_message("user", question)
        self.memory.add_message("assistant", answer)
        return AgentResult(
            answer=answer,
            steps=steps,
            intent=intent_result.intent.value,
            total_steps=self.max_steps,
            scratchpad=self.memory.get_scratchpad(),
        )

    # ── 流式入口 ────────────────────────────────────────────────

    async def stream(self, question: str) -> AsyncGenerator[dict, None]:
        """
        流式推理，逐步 yield 事件字典：
          {"type": "intent",       "data": intent_str}
          {"type": "thought",      "data": thought_text}
          {"type": "action",       "data": {"name": ..., "input": ...}}
          {"type": "observation",  "data": observation_str}
          {"type": "answer",       "data": answer_str}
          {"type": "done",         "data": {"total_steps": n}}
        """
        history = await self.memory.get_history()
        self.memory.reset_working_memory()

        # 意图分类
        intent_result = await self.intent_classifier.classify(question, history)
        yield {"type": "intent", "data": intent_result.intent.value}

        if intent_result.intent != IntentType.KNOWLEDGE_QUERY:
            reply = intent_result.suggested_reply or self._default_reply(intent_result.intent)
            self.memory.add_message("user", question)
            self.memory.add_message("assistant", reply)
            yield {"type": "answer", "data": reply}
            yield {"type": "done", "data": {"total_steps": 0}}
            return

        history_text = self._format_history(history)

        for step_num in range(1, self.max_steps + 1):
            scratchpad = self.memory.get_scratchpad()
            prompt = _REACT_SYSTEM_PROMPT.format(
                tools=self.tools.get_tools_prompt(),
                history=history_text,
                scratchpad=scratchpad,
                question=question,
            )

            # 在线程池中运行同步 stream，通过队列桥接
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            loop = asyncio.get_event_loop()

            def _produce():
                try:
                    for chunk in self.llm.stream(prompt):
                        loop.call_soon_threadsafe(queue.put_nowait, chunk)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            loop.run_in_executor(None, _produce)

            raw_parts: list[str] = []
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                raw_parts.append(chunk)

            raw_output = "".join(raw_parts)

            # 解析并 yield 事件
            final_match = _FINAL_ANSWER_RE.search(raw_output)
            if final_match:
                answer = final_match.group(1).strip()
                yield {"type": "thought", "data": raw_output}
                yield {"type": "answer", "data": answer}
                self.memory.append_step(raw_output)
                self.memory.add_message("user", question)
                self.memory.add_message("assistant", answer)
                yield {"type": "done", "data": {"total_steps": step_num}}
                return

            action_match = _ACTION_RE.search(raw_output)
            action_input_match = _ACTION_INPUT_RE.search(raw_output)

            if not action_match:
                yield {"type": "answer", "data": raw_output.strip()}
                self.memory.add_message("user", question)
                self.memory.add_message("assistant", raw_output.strip())
                yield {"type": "done", "data": {"total_steps": step_num}}
                return

            action_name = action_match.group(1).strip()
            action_input = action_input_match.group(1).strip() if action_input_match else ""

            yield {"type": "thought", "data": raw_output}
            yield {"type": "action", "data": {"name": action_name, "input": action_input}}

            tool_result = await self.tools.acall(action_name, query=action_input)
            observation = str(tool_result)
            yield {"type": "observation", "data": observation}

            step_text = f"{raw_output}\n观察: {observation}"
            self.memory.append_step(step_text)

        # 超过最大步数
        forced_prompt = (
            f"以下是推理过程：\n{self.memory.get_scratchpad()}\n\n"
            f"请根据以上信息，对用户问题「{question}」给出最终回答："
        )
        answer = await self.llm.ainvoke(forced_prompt)
        self.memory.add_message("user", question)
        self.memory.add_message("assistant", answer)
        yield {"type": "answer", "data": answer}
        yield {"type": "done", "data": {"total_steps": self.max_steps}}

    # ── 工具方法 ─────────────────────────────────────────────────

    @staticmethod
    def _format_history(history: list[dict]) -> str:
        if not history:
            return "（无历史对话）"
        lines = []
        for msg in history:
            role = "用户" if msg.get("role") == "user" else "助手"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)

    @staticmethod
    def _default_reply(intent: IntentType) -> str:
        replies = {
            IntentType.CHITCHAT: "您好！我是企业知识库助手，有什么关于企业文档的问题我可以帮您解答吗？",
            IntentType.OUT_OF_SCOPE: "抱歉，您的问题超出了我的服务范围。我专注于解答与企业知识库相关的问题，请重新描述您的需求。",
            IntentType.NEED_CLARIFY: "您的问题比较宽泛，请提供更多具体信息，例如：您想了解哪个具体文档或主题？",
        }
        return replies.get(intent, "我无法理解您的问题，请重新描述。")
