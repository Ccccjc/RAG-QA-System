"""
RAG 知识库智能问答系统 - Streamlit 前端
======================================

两种问答模式：

- **RAG 问答**：走 `/chat/stream`，逐 token 流式返回，附引用来源
- **Agent 问答**：走 `/agent/stream`，实时展示 ReAct 推理过程
  （意图 →〔思考〕→ 行动 → 观察），结束后可展开回看

注：Agent 的**成本指标**（步数 / 工具调用数 / prompt 字符数）在后端
`AgentState` 与 `/health/metrics` 里聚合，**本前端不展示** ——
流式 `done` 事件只带 `total_steps`，没有成本字段。
「思考」事件也只在模型于工具调用轮里附带了说明文本时才出现，不是每轮都有。

两者共用同一套会话（session）与文档库。
"""
import streamlit as st

from services.agent_service import agent_service
from services.api_client import APIError
from services.chat_service import chat_service
from services.document_service import document_service
from utils.config import config
from utils.helpers import format_datetime, truncate_text

MODE_RAG = "RAG 问答"
MODE_AGENT = "Agent 问答"
UPLOAD_TYPES = ["pdf", "txt", "docx", "md"]   # 与后端 ALLOWED_UPLOAD_EXTENSIONS 对齐


# ==================== 页面配置 ====================
st.set_page_config(
    page_title="RAG 知识库问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================== 状态初始化 ====================
def init_session_state() -> None:
    """初始化 session_state"""
    st.session_state.setdefault("current_session_id", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("documents", [])
    st.session_state.setdefault("sessions", [])
    st.session_state.setdefault("qa_mode", MODE_RAG)


init_session_state()


# ==================== 侧边栏 - 文档管理 ====================
def render_document_manager() -> None:
    """渲染文档管理组件"""
    st.sidebar.header("文档管理")

    uploaded_file = st.sidebar.file_uploader(
        "上传文档",
        type=UPLOAD_TYPES,
        help="支持 PDF / TXT / DOCX / Markdown",
    )

    if uploaded_file:
        if st.sidebar.button("确认上传", key="upload_btn"):
            with st.sidebar.spinner("正在处理文档..."):
                try:
                    result = document_service.upload_document(uploaded_file)
                    st.sidebar.success(
                        f"上传成功: {result.get('filename', uploaded_file.name)}"
                    )
                    st.session_state.documents = document_service.get_documents()
                except APIError as e:
                    st.sidebar.error(f"上传失败: {e.message}")

    st.sidebar.divider()
    st.sidebar.subheader("已上传文档")
    if st.sidebar.button("刷新", key="refresh_docs"):
        st.session_state.documents = document_service.get_documents()

    docs = st.session_state.documents
    if not docs:
        st.sidebar.info("暂无文档")
        return

    for doc in docs:
        with st.sidebar.container():
            col1, col2 = st.sidebar.columns([4, 1])
            with col1:
                st.write(f"**{doc.get('filename', '未知')}**")
                status = doc.get("status", "unknown")
                emoji = {"completed": "✅", "processing": "⏳", "failed": "❌"}.get(status, "❓")
                st.caption(f"{emoji} {status} | {doc.get('chunk_count', 0)} 个片段")
            with col2:
                if st.button("🗑️", key=f"del_doc_{doc.get('id')}"):
                    if document_service.delete_document(doc.get("id")):
                        st.session_state.documents = document_service.get_documents()
                        st.rerun()


# ==================== 侧边栏 - 问答模式 ====================
def render_mode_selector() -> None:
    """渲染问答模式选择"""
    st.sidebar.divider()
    st.sidebar.header("问答模式")

    options = [MODE_RAG, MODE_AGENT]
    st.session_state.qa_mode = st.sidebar.radio(
        "选择链路",
        options,
        index=options.index(st.session_state.qa_mode),
        help="RAG：单次检索生成，快；Agent：ReAct 推理，可多次检索并展示思考过程",
    )

    if st.session_state.qa_mode == MODE_AGENT:
        st.sidebar.caption("💡 Agent 会展示完整的思考 / 行动 / 观察过程")
    else:
        st.sidebar.caption("💡 RAG 逐字流式返回，并附引用来源")


# ==================== 侧边栏 - 会话管理 ====================
def render_session_manager() -> None:
    """渲染会话管理组件"""
    st.sidebar.divider()
    st.sidebar.header("会话历史")

    if st.sidebar.button("新建会话", key="new_session"):
        st.session_state.current_session_id = None
        st.session_state.messages = []
        st.rerun()

    if st.sidebar.button("刷新会话", key="refresh_sessions"):
        st.session_state.sessions = chat_service.get_sessions()

    sessions = st.session_state.sessions
    if not sessions:
        st.sidebar.info("暂无历史会话")
        return

    for session in sessions:
        with st.sidebar.container():
            col1, col2 = st.sidebar.columns([4, 1])
            with col1:
                title = session.get("title", "未命名会话")
                session_id = session.get("session_id", "")
                is_current = st.session_state.current_session_id == session_id

                if st.button(
                    f"{'▶ ' if is_current else ''}{truncate_text(title, 15)}",
                    key=f"session_{session_id}",
                    type="primary" if is_current else "secondary",
                ):
                    st.session_state.current_session_id = session_id
                    history = chat_service.get_history(session_id)
                    st.session_state.messages = history.get("messages", [])
                    st.rerun()

                st.caption(
                    f"{format_datetime(session.get('created_at', ''))} | "
                    f"{session.get('message_count', 0)} 条消息"
                )
            with col2:
                if st.button("🗑️", key=f"del_session_{session_id}"):
                    if chat_service.delete_session(session_id):
                        if st.session_state.current_session_id == session_id:
                            st.session_state.current_session_id = None
                            st.session_state.messages = []
                        st.session_state.sessions = chat_service.get_sessions()
                        st.rerun()


# ==================== 渲染工具 ====================
def _remember_session(session_id) -> None:
    """首次拿到会话 ID 时记住它，后续轮次才能续接同一会话"""
    if session_id and not st.session_state.current_session_id:
        st.session_state.current_session_id = session_id


def _render_sources(sources) -> None:
    """渲染引用来源"""
    if not sources:
        return
    with st.expander(f"📖 引用来源 ({len(sources)} 条)"):
        for i, source in enumerate(sources[: config.MAX_DISPLAY_SOURCES], 1):
            st.markdown(f"**来源 {i}: {source.get('document_name', '未知文档')}**")
            page = source.get("page")
            prefix = f"第 {page} 页 | " if page else ""
            st.caption(f"{prefix}相似度: {source.get('score', 0.0):.2f}")
            st.text(truncate_text(source.get("content", ""), 300))
            st.divider()


def _render_reasoning(steps) -> None:
    """渲染 Agent 的推理过程（历史消息回看时用）

    步数口径：**工具调用步数**（len(steps)，steps 里每条都对应一次工具调用）。
    必须和「运行中」面板显示的数字一致 —— 那边现在也用同一个口径，
    否则同一轮对话会出现「运行中 2 步、回看 3 步」的矛盾（见 `_handle_agent_turn`）。
    """
    if not steps:
        return
    with st.expander(f"🧠 推理过程 ({len(steps)} 步)"):
        for i, step in enumerate(steps, 1):
            action = step.get("action")
            if action:
                st.markdown(
                    f"**步骤 {i} · 行动** `{action}` "
                    f"输入：`{truncate_text(str(step.get('action_input', '')), 200)}`"
                )
            else:
                st.markdown(f"**步骤 {i} · 最终思考**")
            thought = step.get("thought") or ""
            if thought:
                st.caption(truncate_text(thought, 400))
            observation = step.get("observation")
            if observation:
                st.code(truncate_text(observation, 500), language=None)
            st.divider()


# ==================== 主内容区 - 两种问答链路 ====================
def _handle_rag_turn(prompt: str) -> None:
    """RAG 链路：流式渲染正文，结束后展示引用来源"""
    captured = {"sources": [], "session_id": None}

    with st.chat_message("assistant", avatar="🤖"):
        def _stream():
            for event in chat_service.stream_query(
                prompt, st.session_state.current_session_id
            ):
                etype = event.get("type")
                if etype == "delta":
                    yield event.get("data", "")
                elif etype == "sources":
                    data = event.get("data") or {}
                    captured["sources"] = data.get("sources") or []
                    captured["session_id"] = data.get("session_id")

        try:
            # st.write_stream 逐段渲染并返回拼接后的完整文本
            answer = st.write_stream(_stream()) or ""
        except APIError as e:
            st.error(f"抱歉，发生错误: {e.message}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"发生错误: {e.message}", "sources": []}
            )
            return

        _render_sources(captured["sources"])

    _remember_session(captured["session_id"])
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": captured["sources"]}
    )


def _handle_agent_turn(prompt: str) -> None:
    """Agent 链路：实时展示推理过程，再给出回答"""
    steps: list = []
    answer = ""

    with st.chat_message("assistant", avatar="🤖"):
        try:
            with st.status("正在推理…", expanded=True) as status:
                for event in agent_service.stream_query(
                    prompt, st.session_state.current_session_id
                ):
                    etype = event.get("type")
                    data = event.get("data")

                    if etype == "session":
                        _remember_session((data or {}).get("session_id"))
                    elif etype == "intent":
                        status.write(f"**意图**：`{data}`")
                    elif etype == "thought":
                        status.write("**思考**")
                        status.caption(truncate_text(data or "", 500))
                    elif etype == "action":
                        payload = data or {}
                        status.write(
                            f"**行动**：`{payload.get('name')}` ← "
                            f"{truncate_text(str(payload.get('input', '')), 200)}"
                        )
                        steps.append(
                            {
                                "action": payload.get("name"),
                                "action_input": payload.get("input"),
                            }
                        )
                    elif etype == "observation":
                        status.code(truncate_text(data or "", 600), language=None)
                        if steps:
                            steps[-1]["observation"] = data
                    elif etype == "answer":
                        answer = data or ""
                        # 这里**不**往 steps 里补一条占位步。
                        # 曾经的写法是 steps.append({"thought": "最终回答", ...})，于是
                        # 「运行中」面板用后端 total_steps、回看面板用 len(steps)，
                        # 同一轮对话会一个显示 2 步、一个显示 3 步（实测踩到）。
                        # 现在两边统一按「工具调用步数」计：steps 里每条 = 一次工具调用。
                        # 那条占位步本身也没有信息量 —— 它的正文就是硬编码的「最终回答」，
                        # 而真正的答案就渲染在展开面板的上方。
                    elif etype == "done":
                        # done 事件当前只带 total_steps，而口径是「推理轮次」，
                        # 与面板里展示的「工具调用步数」不是一回事，所以这里不再使用它。
                        # 若以后要展示成本，需要后端在 done 里补 tool_calls / prompt_chars。
                        pass

                status.update(
                    label=f"推理完成（{len(steps)} 步）",
                    state="complete",
                    expanded=False,
                )
        except APIError as e:
            st.error(f"抱歉，发生错误: {e.message}")
            return

        if answer:
            st.write(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": [], "reasoning": steps}
    )


# ==================== 主内容区 - 对话界面 ====================
def render_chat_interface() -> None:
    """渲染对话界面"""
    st.title("📚 RAG 知识库智能问答系统")
    st.caption("基于检索增强生成技术的企业知识库问答系统，支持多轮对话与溯源")

    mode = st.session_state.qa_mode
    if st.session_state.current_session_id:
        st.info(f"当前会话: {st.session_state.current_session_id[:8]}... | 模式: {mode}")
    else:
        st.info(f"新会话模式 | 模式: {mode}")

    st.divider()

    messages = st.session_state.messages
    if not messages:
        st.markdown("""
        ### 👋 欢迎使用知识库问答系统

        **使用说明：**
        1. 在左侧上传文档（PDF / TXT / DOCX / Markdown）
        2. 等待文档处理完成
        3. 选择 **RAG 问答**（快速、带引用来源）或 **Agent 问答**（展示推理过程）
        4. 在下方输入框提问

        **提示：** 系统支持多轮对话，会记住上下文哦！
        """)
    else:
        for msg in messages:
            role = msg.get("role", "user")
            if role == "user":
                with st.chat_message("user", avatar="🧑"):
                    st.write(msg.get("content", ""))
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.write(msg.get("content", ""))
                    _render_reasoning(msg.get("reasoning"))
                    _render_sources(msg.get("sources"))

    if prompt := st.chat_input("请输入您的问题..."):
        with st.chat_message("user", avatar="🧑"):
            st.write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        if mode == MODE_AGENT:
            _handle_agent_turn(prompt)
        else:
            _handle_rag_turn(prompt)


# ==================== 主函数 ====================
def main() -> None:
    """主函数"""
    render_document_manager()
    render_mode_selector()
    render_session_manager()
    render_chat_interface()


if __name__ == "__main__":
    main()
