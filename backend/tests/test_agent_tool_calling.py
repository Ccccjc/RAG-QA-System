"""
Agent 原生 Function Calling 与 Typed State 的测试
=================================================

覆盖 D-1 / D-2 两项优化：

- 工具以 JSON Schema 下发，模型返回结构化 tool_calls，参数不再靠正则解析
- 工具结果以 role="tool" 写回消息序列，模型据此续推
- 不支持工具协议时自动回退文本 ReAct 协议
- 消息序列裁剪不会拆散 assistant(tool_calls) 与 tool 结果
- AgentState 的步骤记录与 token 成本计量
"""
from __future__ import annotations

import json

import pytest

from app.ai.agents.intent_classifier import IntentResult, IntentType
from app.ai.agents.memory_manager import MemoryManager
from app.ai.agents.react_agent import ReActAgent
from app.ai.agents.state import AgentState, AgentStep
from app.ai.llm.base import ChatTurn, ToolCall
from app.ai.llm.openai_compatible import _parse_arguments
from app.ai.tools.builtin_tools import build_builtin_tools
from app.ai.tools.tool_registry import Tool, ToolRegistry


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class FakeIntentClassifier:
    def __init__(self, intent: IntentType = IntentType.KNOWLEDGE_QUERY):
        self.intent = intent

    async def classify(self, question, history=None) -> IntentResult:
        return IntentResult(intent=self.intent, confidence=0.9, reason="test")


class FakeToolCallingLLM:
    """按脚本逐轮返回 ChatTurn，并记录每次收到的消息与工具 schema"""

    def __init__(self, turns: list[ChatTurn]):
        self._turns = list(turns)
        self.calls: list[dict] = []

    @property
    def supports_tool_calling(self) -> bool:
        return True

    async def achat(self, messages, tools=None) -> ChatTurn:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self._turns:
            return ChatTurn(content="（脚本耗尽）")
        return self._turns.pop(0)


class FakeTextLLM:
    """不支持工具协议：应触发文本协议回退"""

    supports_tool_calling = False

    def __init__(self, response: str = "思考: 信息已足够\n最终回答: 文本协议答案"):
        self._response = response
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._response


class FakeTextStreamLLM(FakeTextLLM):
    """文本协议的**流式**回退：把固定响应逐字符 astream 出来"""

    async def astream(self, prompt: str):
        self.prompts.append(prompt)
        for char in self._response:
            yield char


class FakeRetriever:
    def __init__(self, chunks=None):
        self._chunks = chunks or []

    def retrieve(self, query, top_k=None, user_id=None):
        return list(self._chunks)


def make_agent(llm, registry, intent=IntentType.KNOWLEDGE_QUERY, max_steps=None) -> ReActAgent:
    memory = MemoryManager(llm=llm, max_history=10, compress_threshold=20)
    return ReActAgent(
        llm=llm,
        tool_registry=registry,
        intent_classifier=FakeIntentClassifier(intent),
        memory_manager=memory,
        max_steps=max_steps,
    )


async def _lookup(q: str) -> str:
    return f"知识:{q}"


def registry_with_lookup() -> ToolRegistry:
    registry = ToolRegistry()
    registry.add(
        Tool(
            name="lookup",
            description="查询知识库",
            async_func=_lookup,
            parameters_schema={
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        )
    )
    return registry


# --------------------------------------------------------------------------- #
# D-1 原生工具调用
# --------------------------------------------------------------------------- #
class TestNativeToolCalling:
    async def test_executes_tool_then_returns_answer(self):
        llm = FakeToolCallingLLM(
            [
                ChatTurn(
                    content="",
                    tool_calls=[ToolCall(id="call_1", name="lookup", arguments={"q": "RAG"})],
                ),
                ChatTurn(content="RAG 是检索增强生成。"),
            ]
        )
        agent = make_agent(llm, registry_with_lookup())

        result = await agent.run("什么是 RAG")

        assert result.answer == "RAG 是检索增强生成。"
        assert result.total_steps == 2
        assert result.tool_calls == 1
        assert agent.use_native_tools is True

    async def test_tool_schema_is_sent_on_first_turn(self):
        llm = FakeToolCallingLLM([ChatTurn(content="无需工具")])
        agent = make_agent(llm, registry_with_lookup())

        await agent.run("你好")

        tools = llm.calls[0]["tools"]
        assert tools and tools[0]["type"] == "function"
        assert tools[0]["function"]["name"] == "lookup"

    async def test_tool_result_is_written_back_as_tool_message(self):
        llm = FakeToolCallingLLM(
            [
                ChatTurn(tool_calls=[ToolCall(id="c1", name="lookup", arguments={"q": "RAG"})]),
                ChatTurn(content="答案"),
            ]
        )
        agent = make_agent(llm, registry_with_lookup())

        await agent.run("问题")

        second_turn_messages = llm.calls[1]["messages"]
        tool_messages = [m for m in second_turn_messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["tool_call_id"] == "c1"
        assert "知识:RAG" in tool_messages[0]["content"]

        # assistant 消息需带 tool_calls，模型才能对上 tool_call_id
        assistant = next(m for m in second_turn_messages if m.get("role") == "assistant")
        assert assistant["tool_calls"][0]["function"]["name"] == "lookup"

    async def test_max_steps_forces_final_answer(self):
        """模型每轮都要求调工具时，达到上限必须收敛而不是空转"""
        turns = [
            ChatTurn(tool_calls=[ToolCall(id=f"c{i}", name="lookup", arguments={"q": "x"})])
            for i in range(3)
        ] + [ChatTurn(content="强制给出的答案")]
        llm = FakeToolCallingLLM(turns)
        agent = make_agent(llm, registry_with_lookup(), max_steps=3)

        result = await agent.run("问题")

        assert result.answer == "强制给出的答案"
        assert result.total_steps == 3
        assert result.tool_calls == 3

    async def test_unknown_tool_degrades_to_observation(self):
        """模型幻觉出工具名时，应作为观察结果返回而不是抛穿循环"""
        llm = FakeToolCallingLLM(
            [
                ChatTurn(tool_calls=[ToolCall(id="c1", name="不存在的工具", arguments={})]),
                ChatTurn(content="抱歉，我换个方式回答。"),
            ]
        )
        agent = make_agent(llm, registry_with_lookup())

        result = await agent.run("问题")

        assert result.answer == "抱歉，我换个方式回答。"
        assert result.steps[0].observation is not None
        assert "未知工具" in result.steps[0].observation


class TestTextProtocolFallback:
    async def test_falls_back_when_tools_unsupported(self):
        llm = FakeTextLLM()
        agent = make_agent(llm, registry_with_lookup())

        assert agent.use_native_tools is False
        result = await agent.run("问题")

        assert result.answer == "文本协议答案"
        assert llm.prompts, "回退路径应当走文本 Prompt"

    async def test_non_knowledge_intent_skips_loop(self):
        llm = FakeToolCallingLLM([])
        agent = make_agent(llm, registry_with_lookup(), intent=IntentType.CHITCHAT)

        result = await agent.run("你好呀")

        assert result.total_steps == 0
        assert result.steps == []
        assert llm.calls == [], "闲聊不应发起任何模型调用"


class TestNativeStreaming:
    """原生工具调用的流式路径（与 run() 同一套循环，逐事件推送）"""

    async def test_streams_each_step_then_answer(self):
        llm = FakeToolCallingLLM(
            [
                ChatTurn(
                    content="我先查一下知识库",
                    tool_calls=[ToolCall(id="c1", name="lookup", arguments={"q": "RAG"})],
                ),
                ChatTurn(content="RAG 是检索增强生成。"),
            ]
        )
        agent = make_agent(llm, registry_with_lookup())

        events = [e async for e in agent.stream("什么是 RAG")]

        assert [e["type"] for e in events] == [
            "intent", "thought", "action", "observation", "answer", "done",
        ]
        assert events[1]["data"] == "我先查一下知识库"
        assert events[2]["data"]["name"] == "lookup"
        assert "知识:RAG" in events[3]["data"]
        assert events[4]["data"] == "RAG 是检索增强生成。"
        assert events[5]["data"]["total_steps"] == 2

    async def test_stream_uses_native_path_when_supported(self):
        llm = FakeToolCallingLLM([ChatTurn(content="直接回答")])
        agent = make_agent(llm, registry_with_lookup())

        events = [e async for e in agent.stream("q")]

        assert llm.calls, "支持工具协议时，流式也应走 achat 而非文本协议"
        assert [e["type"] for e in events] == ["intent", "answer", "done"]
        assert events[1]["data"] == "直接回答"

    async def test_tool_result_is_written_back_during_stream(self):
        llm = FakeToolCallingLLM(
            [
                ChatTurn(tool_calls=[ToolCall(id="c1", name="lookup", arguments={"q": "x"})]),
                ChatTurn(content="答案"),
            ]
        )
        agent = make_agent(llm, registry_with_lookup())

        [e async for e in agent.stream("q")]

        messages = llm.calls[1]["messages"]
        assert any(
            m.get("role") == "tool" and m.get("tool_call_id") == "c1" for m in messages
        ), "工具结果必须以 role=tool 写回，模型才能续推"

    async def test_no_thought_event_when_tool_turn_has_no_text(self):
        """工具调用轮没有文本时不应发空的 thought 事件"""
        llm = FakeToolCallingLLM(
            [
                ChatTurn(content="", tool_calls=[ToolCall(id="c1", name="lookup", arguments={"q": "x"})]),
                ChatTurn(content="答案"),
            ]
        )
        agent = make_agent(llm, registry_with_lookup())

        events = [e async for e in agent.stream("q")]

        assert not any(e["type"] == "thought" for e in events)

    async def test_max_steps_emits_forced_answer(self):
        turns = [
            ChatTurn(tool_calls=[ToolCall(id=f"c{i}", name="lookup", arguments={"q": "x"})])
            for i in range(3)
        ] + [ChatTurn(content="强制给出的答案")]
        llm = FakeToolCallingLLM(turns)
        agent = make_agent(llm, registry_with_lookup(), max_steps=3)

        events = [e async for e in agent.stream("q")]

        assert events[-2]["type"] == "answer"
        assert events[-2]["data"] == "强制给出的答案"
        assert events[-1]["data"]["total_steps"] == 3

    async def test_chitchat_short_circuits_without_model_call(self):
        llm = FakeToolCallingLLM([])
        agent = make_agent(llm, registry_with_lookup(), intent=IntentType.CHITCHAT)

        events = [e async for e in agent.stream("你好")]

        assert [e["type"] for e in events] == ["intent", "answer", "done"]
        assert llm.calls == []


class TestTextProtocolStreamingFallback:
    async def test_falls_back_and_parses_final_answer(self):
        llm = FakeTextStreamLLM("思考: 信息已足够\n最终回答: 文本流式答案")
        agent = make_agent(llm, registry_with_lookup())

        assert agent.use_native_tools is False
        events = [e async for e in agent.stream("q")]

        assert [e["type"] for e in events] == ["intent", "thought", "answer", "done"]
        assert events[2]["data"] == "文本流式答案"
        assert llm.prompts, "回退路径应走 astream"


class TestMessageTrimming:
    def test_trim_does_not_orphan_tool_messages(self):
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u1" + "x" * 9000},   # 超预算，应被丢弃
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "obs"},
            {"role": "user", "content": "u2"},
        ]

        trimmed = ReActAgent._trim_native_messages(messages)

        roles = [m["role"] for m in trimmed]
        assert roles[0] == "system"
        assert roles[1] == "user", "裁剪后必须从完整的一轮（user）开始"
        assert "tool" not in roles, "不能留下没有对应 tool_calls 的孤立 tool 结果"
        assert roles[-1] == "user"

    def test_trim_keeps_recent_user_question(self):
        messages = [
            {"role": "user", "content": "旧问题" + "x" * 9000},
            {"role": "assistant", "content": "旧回答"},
            {"role": "user", "content": "当前问题"},
        ]

        trimmed = ReActAgent._trim_native_messages(messages)

        assert trimmed[-1]["content"] == "当前问题"


# --------------------------------------------------------------------------- #
# D-2 Typed State
# --------------------------------------------------------------------------- #
class TestAgentState:
    def test_accumulates_steps_and_metrics(self):
        state = AgentState(question="q")
        state.append_step(
            AgentStep(thought="t1", action="lookup", action_input="x", observation="o"),
            prompt_chars=100,
        )
        state.append_step(
            AgentStep(thought="t2", action=None, action_input=None, observation=None, is_final=True),
            prompt_chars=50,
        )

        assert state.tool_call_count == 1
        assert state.prompt_chars == 150

        result = state.to_result(answer="ans", total_steps=2, scratchpad="sp")
        assert result.tool_calls == 1
        assert result.prompt_chars == 150
        assert result.intent == "knowledge_query"


# --------------------------------------------------------------------------- #
# 协议数据结构与工具 schema
# --------------------------------------------------------------------------- #
class TestProtocolDataStructures:
    def test_chat_turn_serializes_tool_calls(self):
        turn = ChatTurn(
            content="",
            tool_calls=[ToolCall(id="c1", name="lookup", arguments={"q": "RAG"})],
        )

        message = turn.as_assistant_message()

        assert message["role"] == "assistant"
        assert message["tool_calls"][0]["function"]["name"] == "lookup"
        assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"q": "RAG"}

    def test_chat_turn_without_tool_calls_has_no_tool_calls_key(self):
        assert "tool_calls" not in ChatTurn(content="hi").as_assistant_message()

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (None, {}),
            ("", {}),
            ("not json", {}),
            ('{"a": 1}', {"a": 1}),
            ("[1, 2]", {}),          # 非对象，按空参数处理
        ],
    )
    def test_parse_arguments_is_defensive(self, raw, expected):
        assert _parse_arguments(raw) == expected


class TestToolSchemas:
    def test_builtin_tools_expose_valid_openai_schemas(self):
        registry = build_builtin_tools(retriever=FakeRetriever())

        schemas = registry.to_openai_schemas()
        by_name = {s["function"]["name"]: s for s in schemas}

        assert set(by_name) == {
            "search_knowledge_base",
            "get_document_detail",
            "calculator",
        }
        for schema in schemas:
            assert schema["type"] == "function"
            assert schema["function"]["parameters"]["type"] == "object"

        assert by_name["get_document_detail"]["function"]["parameters"]["required"] == ["doc_id"]
        assert by_name["search_knowledge_base"]["function"]["parameters"]["required"] == ["query"]

    def test_tool_without_schema_still_produces_valid_schema(self):
        registry = ToolRegistry()
        registry.add(Tool(name="bare", description="无 schema 的工具", func=lambda: "ok"))

        schema = registry.to_openai_schemas()[0]["function"]

        assert schema["parameters"] == {"type": "object", "properties": {}}
