"""
ReAct Agent（双策略）
=====================

按 LLM 能力自动选择推理策略，二者共享同一份 ``AgentState``，产出同样的
``AgentResult``，因此上层（AgentService / API）无需感知差异。

策略一：原生 Function Calling（``run`` 非流式路径，首选）
    直接把工具的 JSON Schema 下发给模型（OpenAI ``tools`` 协议），模型返回
    结构化的 ``tool_calls``，参数是 JSON。不需要解析模型的自由文本，从根上
    消除了「少写换行 / 用英文冒号 / 多输出一句解释就解析失败」的脆弱性。

策略二：文本 ReAct 协议（回退）
    模型不支持工具协议时（Mock 模式、部分兼容端点）使用：Prompt 约定
    「思考/行动/行动输入」格式，正则解析。

两条路径都同时提供非流式（``run``）与流式（``stream``）实现，
流式的事件粒度是「一步」而非「一个 token」——原因见 ``_stream_with_tools``。

格式约定（文本协议）：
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

import json
import re
from collections.abc import AsyncGenerator
from typing import Any, Optional

from app.ai.agents.intent_classifier import IntentClassifier, IntentType
from app.ai.agents.memory_manager import MemoryManager
from app.ai.agents.state import AgentResult, AgentState, AgentStep
from app.ai.context import (
    format_history,
    select_history_within_budget,
    truncate_keep_tail,
)
from app.ai.llm.base import BaseLLM, ToolCall
from app.ai.tools.tool_registry import ToolRegistry
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# ── Prompt 模板 ─────────────────────────────────────────────────

_NATIVE_SYSTEM_PROMPT = """\
你是一个企业知识库智能助手，可以调用工具来检索企业知识库。

规则：
1. 需要企业知识库中的事实信息时，调用工具获取，不要凭记忆编造
2. 可以连续多次调用工具；工具返回的内容不足以回答时可以再换问法检索
3. 知识库中没有相关内容时，如实告知用户
4. 闲聊、问候或与知识库无关的请求，直接回答即可，无需调用工具
5. 回答要准确、简洁、有条理
"""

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

_FORCE_ANSWER_SUFFIX = "请根据以上信息，直接给出最终回答，不要再调用工具。"

_FINAL_ANSWER_RE = re.compile(r"最终回答[:：]\s*(.+)", re.DOTALL)
_ACTION_RE = re.compile(r"行动[:：]\s*(\S+)")
_ACTION_INPUT_RE = re.compile(r"行动输入[:：]\s*(.+?)(?=\n思考|\n行动|\n最终回答|$)", re.DOTALL)


# ── ReActAgent ──────────────────────────────────────────────────

class ReActAgent:
    """
    ReAct Agent

    职责：
    - 接收用户问题，先做意图分类，非知识查询类直接返回
    - 进入 Thought-Action-Observation 推理循环（原生工具调用或文本协议）
    - 通过 MemoryManager 管理三层记忆
    """

    def __init__(
        self,
        llm: BaseLLM,
        tool_registry: ToolRegistry,
        intent_classifier: IntentClassifier,
        memory_manager: MemoryManager,
        max_steps: Optional[int] = None,
    ) -> None:
        self.llm = llm
        self.tools = tool_registry
        self.intent_classifier = intent_classifier
        self.memory = memory_manager
        self.max_steps = max_steps if max_steps is not None else settings.AGENT_MAX_STEPS
        # 原生工具调用优先；不支持（Mock 模式 / 兼容端点）时回退文本协议
        self.use_native_tools = bool(getattr(llm, "supports_tool_calling", False))
        self._tool_schemas = self.tools.to_openai_schemas() if self.use_native_tools else []

    # ------------------------------------------------------------------ #
    # 非流式入口
    # ------------------------------------------------------------------ #
    async def run(self, question: str) -> AgentResult:
        """执行完整推理，返回最终结果"""
        history = await self.memory.get_history()
        self.memory.reset_working_memory()

        intent_result = await self.intent_classifier.classify(question, history)
        logger.info(
            "Intent: %s (%.2f) - %s",
            intent_result.intent,
            intent_result.confidence,
            intent_result.reason,
        )

        state = AgentState(question=question, intent=intent_result.intent)

        # 非知识查询：直接返回，不走推理循环
        if intent_result.intent != IntentType.KNOWLEDGE_QUERY:
            reply = intent_result.suggested_reply or self._default_reply(intent_result.intent)
            return self._finish(state, reply, total_steps=0)

        if self.use_native_tools:
            logger.debug("使用原生 function calling（tools=%d）", len(self._tool_schemas))
            return await self._run_with_tools(state, history)
        return await self._run_with_text_protocol(state, history)

    # ------------------------------------------------------------------ #
    # 策略一：原生 Function Calling
    # ------------------------------------------------------------------ #
    async def _run_with_tools(self, state: AgentState, history: list[dict]) -> AgentResult:
        state.messages = self._build_native_messages(state.question, history)

        for step_num in range(1, self.max_steps + 1):
            turn = await self.llm.achat(state.messages, tools=self._tool_schemas)
            prompt_chars = len(str(state.messages))

            # 模型不再调用工具 → 本轮文本就是最终回答
            if not turn.tool_calls:
                content = turn.content or ""
                state.append_step(
                    AgentStep(
                        thought=content,
                        action=None,
                        action_input=None,
                        observation=None,
                        is_final=True,
                    ),
                    prompt_chars,
                )
                return self._finish(state, content.strip(), step_num)

            # 回写 assistant 消息（含 tool_calls），再逐个执行并追加 tool 结果
            state.messages.append(turn.as_assistant_message())
            for call in turn.tool_calls:
                step, tool_message = await self._execute_tool_call(call, turn.content or "")
                state.append_step(step, prompt_chars)
                state.messages.append(tool_message)

        logger.warning("达到最大步数 %d，强制生成答案", self.max_steps)
        answer = await self._force_final_answer(state)
        return self._finish(state, answer, self.max_steps)

    async def _execute_tool_call(
        self, call: ToolCall, thought: str
    ) -> tuple[AgentStep, dict[str, Any]]:
        """执行一次工具调用，返回（步骤记录, 写回消息序列的 tool 消息）"""
        result = await self.tools.acall(call.name, **call.arguments)
        observation = truncate_keep_tail(str(result), settings.MAX_OBSERVATION_CHARS)
        action_input = json.dumps(call.arguments, ensure_ascii=False)

        # 工作记忆同步记一份文本轨迹，使「原生」与「文本」两条策略
        # 持久化下来的 agent_scratchpad 结构一致
        self.memory.append_step(
            f"{thought}\n行动: {call.name}\n行动输入: {action_input}\n观察: {observation}"
        )

        step = AgentStep(
            thought=thought,
            action=call.name,
            action_input=action_input,
            observation=observation,
        )
        return step, {"role": "tool", "tool_call_id": call.id, "content": observation}

    async def _force_final_answer(self, state: AgentState) -> str:
        """超过最大步数：带着已有消息序列（不再给工具）要求模型直接作答"""
        messages = self._trim_native_messages(
            list(state.messages) + [{"role": "user", "content": _FORCE_ANSWER_SUFFIX}]
        )
        turn = await self.llm.achat(messages, tools=None)
        return (turn.content or "").strip()

    def _build_native_messages(self, question: str, history: list[dict]) -> list[dict[str, Any]]:
        """构造原生工具调用的初始消息序列"""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _NATIVE_SYSTEM_PROMPT}
        ]
        for msg in select_history_within_budget(history, settings.MAX_HISTORY_CHARS):
            role = msg.get("role")
            if role not in ("user", "assistant"):
                # 摘要等系统消息并入用户侧：中段出现 system 会被部分端点拒绝
                role = "user"
            messages.append({"role": role, "content": msg.get("content", "")})
        messages.append({"role": "user", "content": question})
        return messages

    @staticmethod
    def _trim_native_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        按字符预算裁剪消息序列

        不能简单地从头部丢弃：那会拆散 ``assistant(tool_calls)`` 与紧随其后的
        ``role="tool"`` 结果，模型侧会因「tool_call_id 找不到对应调用」而报错。
        因此裁剪后向前对齐到最近的 user 消息边界，保证每一轮都是完整的。
        """
        if not messages:
            return messages

        system = messages[0] if messages[0].get("role") == "system" else None
        body = messages[1:] if system else messages

        budget = settings.MAX_SCRATCHPAD_CHARS
        kept: list[dict[str, Any]] = []
        used = 0
        for msg in reversed(body):
            size = len(str(msg.get("content") or ""))
            if kept and used + size > budget:
                break
            kept.append(msg)
            used += size
        kept.reverse()

        # 对齐到完整的一轮（以 user 起始）
        while kept and kept[0].get("role") != "user":
            kept.pop(0)
        if not kept:
            kept = body[-1:]

        return ([system] if system else []) + kept

    # ------------------------------------------------------------------ #
    # 策略二：文本 ReAct 协议
    # ------------------------------------------------------------------ #
    async def _run_with_text_protocol(
        self, state: AgentState, history: list[dict]
    ) -> AgentResult:
        for step_num in range(1, self.max_steps + 1):
            scratchpad = self.memory.get_scratchpad()
            prompt = self._build_prompt(state.question, history, scratchpad)

            raw_output = await self.llm.ainvoke(prompt)
            prompt_chars = len(prompt)
            logger.debug("Step %d raw output:\n%s", step_num, raw_output)

            # 最终回答
            final_match = _FINAL_ANSWER_RE.search(raw_output)
            if final_match:
                answer = final_match.group(1).strip()
                state.append_step(
                    AgentStep(
                        thought=raw_output,
                        action=None,
                        action_input=None,
                        observation=None,
                        is_final=True,
                    ),
                    prompt_chars,
                )
                self.memory.append_step(raw_output)
                return self._finish(state, answer, step_num)

            action_match = _ACTION_RE.search(raw_output)
            action_input_match = _ACTION_INPUT_RE.search(raw_output)

            if not action_match:
                # 模型未按格式输出：把原文当答案，不再空转
                logger.warning("Step %d: 未解析到行动，强制结束", step_num)
                answer = raw_output.strip()
                state.append_step(
                    AgentStep(
                        thought=raw_output,
                        action=None,
                        action_input=None,
                        observation=None,
                        is_final=True,
                    ),
                    prompt_chars,
                )
                return self._finish(state, answer, step_num)

            action_name = action_match.group(1).strip()
            action_input = (
                action_input_match.group(1).strip() if action_input_match else ""
            )

            tool_result = await self.tools.acall(action_name, action_input)
            observation = truncate_keep_tail(
                str(tool_result), settings.MAX_OBSERVATION_CHARS
            )
            state.append_step(
                AgentStep(
                    thought=raw_output,
                    action=action_name,
                    action_input=action_input,
                    observation=observation,
                ),
                prompt_chars,
            )
            self.memory.append_step(f"{raw_output}\n观察: {observation}")

        logger.warning("达到最大步数 %d，强制生成答案", self.max_steps)
        answer = await self._force_answer_from_scratchpad(state.question)
        return self._finish(state, answer, self.max_steps)

    async def _force_answer_from_scratchpad(self, question: str) -> str:
        scratchpad = truncate_keep_tail(
            self.memory.get_scratchpad(), settings.MAX_SCRATCHPAD_CHARS
        )
        prompt = (
            f"以下是推理过程：\n{scratchpad}\n\n"
            f"请根据以上信息，对用户问题「{question}」给出最终回答："
        )
        return await self.llm.ainvoke(prompt)

    # ------------------------------------------------------------------ #
    # 流式入口
    #
    # 事件粒度是「一步」而非「一个 token」：每轮模型输出必须先完整拿到，
    # 才能判断这一轮是工具调用还是最终回答（见 _stream_with_tools 注释）。
    # 因此这里流式化的是**推理过程**——前端能实时看到 思考/行动/观察 逐条出现，
    # 这也是原生与文本两条策略一致的行为。
    # ------------------------------------------------------------------ #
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

        intent_result = await self.intent_classifier.classify(question, history)
        yield {"type": "intent", "data": intent_result.intent.value}

        state = AgentState(question=question, intent=intent_result.intent)

        # 非知识查询：直接返回，不走推理循环
        if intent_result.intent != IntentType.KNOWLEDGE_QUERY:
            reply = intent_result.suggested_reply or self._default_reply(intent_result.intent)
            self._commit_assistant(state, reply)
            state.append_step(
                AgentStep(thought=reply, action=None, action_input=None,
                          observation=None, is_final=True)
            )
            yield {"type": "answer", "data": reply}
            yield {"type": "done", "data": {"total_steps": 0}}
            return

        # 与 run() 一致：支持工具协议走原生，否则回退文本协议
        runner = (
            self._stream_with_tools
            if self.use_native_tools
            else self._stream_with_text_protocol
        )
        async for event in runner(state, history):
            yield event

    # ------------------------------------------------------------------ #
    # 策略一：原生 Function Calling（流式）
    # ------------------------------------------------------------------ #
    async def _stream_with_tools(
        self, state: AgentState, history: list[dict]
    ) -> AsyncGenerator[dict, None]:
        """
        原生工具调用的流式版本

        为什么不逐 token 推给前端：
            一轮模型输出必须先完整拿到，才知道它是「工具调用」还是「最终回答」。
            若乐观地把内容增量当作回答推出去，一旦这一轮其实要调工具，
            已经发出去的内容就得撤回——客户端要额外处理「撤回」事件，
            复杂度换来的收益很小（工具调用轮的内容通常只是过渡性说明）。
            因此这里保持与文本协议相同的粒度：**每轮结束发一次事件**。
        """
        state.messages = self._build_native_messages(state.question, history)

        for step_num in range(1, self.max_steps + 1):
            turn = await self.llm.achat(state.messages, tools=self._tool_schemas)
            prompt_chars = len(str(state.messages))
            content = turn.content or ""

            # 不再调用工具 → 本轮文本即最终回答
            if not turn.tool_calls:
                yield {"type": "answer", "data": content.strip()}
                state.append_step(
                    AgentStep(thought=content, action=None, action_input=None,
                              observation=None, is_final=True),
                    prompt_chars,
                )
                self._commit_assistant(state, content.strip())
                yield {"type": "done", "data": {"total_steps": step_num}}
                return

            # 带工具调用时，同轮文本是推理说明
            if content:
                yield {"type": "thought", "data": content}
            state.messages.append(turn.as_assistant_message())

            for call in turn.tool_calls:
                yield {
                    "type": "action",
                    "data": {
                        "name": call.name,
                        "input": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                step, tool_message = await self._execute_tool_call(call, content)
                state.append_step(step, prompt_chars)
                state.messages.append(tool_message)
                yield {"type": "observation", "data": step.observation}

        logger.warning("达到最大步数 %d，强制生成答案", self.max_steps)
        answer = await self._force_final_answer(state)
        yield {"type": "answer", "data": answer}
        self._commit_assistant(state, answer)
        yield {"type": "done", "data": {"total_steps": self.max_steps}}

    async def _stream_with_text_protocol(
        self, state: AgentState, history: list[dict]
    ) -> AsyncGenerator[dict, None]:
        for step_num in range(1, self.max_steps + 1):
            scratchpad = self.memory.get_scratchpad()
            prompt = self._build_prompt(state.question, history, scratchpad)

            # 原生异步流式，逐段拼接
            raw_parts: list[str] = []
            async for chunk in self.llm.astream(prompt):
                raw_parts.append(chunk)
            raw_output = "".join(raw_parts)
            prompt_chars = len(prompt)

            final_match = _FINAL_ANSWER_RE.search(raw_output)
            if final_match:
                answer = final_match.group(1).strip()
                yield {"type": "thought", "data": raw_output}
                yield {"type": "answer", "data": answer}
                state.append_step(
                    AgentStep(thought=raw_output, action=None, action_input=None,
                              observation=None, is_final=True),
                    prompt_chars,
                )
                self.memory.append_step(raw_output)
                self._commit_assistant(state, answer)
                yield {"type": "done", "data": {"total_steps": step_num}}
                return

            action_match = _ACTION_RE.search(raw_output)
            action_input_match = _ACTION_INPUT_RE.search(raw_output)

            if not action_match:
                yield {"type": "answer", "data": raw_output.strip()}
                state.append_step(
                    AgentStep(thought=raw_output, action=None, action_input=None,
                              observation=None, is_final=True),
                    prompt_chars,
                )
                self._commit_assistant(state, raw_output.strip())
                yield {"type": "done", "data": {"total_steps": step_num}}
                return

            action_name = action_match.group(1).strip()
            action_input = (
                action_input_match.group(1).strip() if action_input_match else ""
            )

            yield {"type": "thought", "data": raw_output}
            yield {"type": "action", "data": {"name": action_name, "input": action_input}}

            tool_result = await self.tools.acall(action_name, action_input)
            observation = truncate_keep_tail(
                str(tool_result), settings.MAX_OBSERVATION_CHARS
            )
            yield {"type": "observation", "data": observation}

            state.append_step(
                AgentStep(
                    thought=raw_output,
                    action=action_name,
                    action_input=action_input,
                    observation=observation,
                ),
                prompt_chars,
            )
            self.memory.append_step(f"{raw_output}\n观察: {observation}")

        answer = await self._force_answer_from_scratchpad(state.question)
        self._commit_assistant(state, answer)
        yield {"type": "answer", "data": answer}
        yield {"type": "done", "data": {"total_steps": self.max_steps}}

    # ------------------------------------------------------------------ #
    # 工具方法
    # ------------------------------------------------------------------ #
    def _finish(self, state: AgentState, answer: str, total_steps: int) -> AgentResult:
        """收敛：落记忆 → 产出结果 → 打点观测"""
        self._commit_assistant(state, answer)
        result = state.to_result(answer, total_steps, self.memory.get_scratchpad())
        logger.info(
            "Agent 完成: intent=%s steps=%d tool_calls=%d prompt_chars=%d",
            result.intent,
            result.total_steps,
            result.tool_calls,
            result.prompt_chars,
        )
        return result

    def _commit_assistant(self, state: AgentState, answer: str) -> None:
        """把本轮问答写入情节记忆（供下一轮历史使用）"""
        self.memory.add_message("user", state.question)
        self.memory.add_message("assistant", answer)

    def _build_prompt(self, question: str, history: list[dict], scratchpad: str) -> str:
        return _REACT_SYSTEM_PROMPT.format(
            tools=self.tools.get_tools_prompt(),
            history=self._format_history(history),
            # scratchpad 每步都完整重注入，必须限长，否则 token 随步数近似平方增长
            scratchpad=truncate_keep_tail(scratchpad, settings.MAX_SCRATCHPAD_CHARS),
            question=question,
        )

    @staticmethod
    def _format_history(history: list[dict]) -> str:
        """格式化对话历史（受 MAX_HISTORY_CHARS 预算约束）"""
        return format_history(history, settings.MAX_HISTORY_CHARS) or "（无历史对话）"

    @staticmethod
    def _default_reply(intent: IntentType) -> str:
        replies = {
            IntentType.CHITCHAT: "您好！我是企业知识库助手，有什么关于企业文档的问题我可以帮您解答吗？",
            IntentType.OUT_OF_SCOPE: "抱歉，您的问题超出了我的服务范围。我专注于解答与企业知识库相关的问题，请重新描述您的需求。",
            IntentType.NEED_CLARIFY: "您的问题比较宽泛，请提供更多具体信息，例如：您想了解哪个具体文档或主题？",
        }
        return replies.get(intent, "我无法理解您的问题，请重新描述。")
