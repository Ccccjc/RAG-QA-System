"""
RAG 知识库智能问答系统 - Streamlit 前端
"""
import streamlit as st
from typing import List, Dict, Any

from services.document_service import document_service
from services.chat_service import chat_service
from services.api_client import APIError
from utils.config import config
from utils.helpers import format_datetime, truncate_text


# ==================== 页面配置 ====================
st.set_page_config(
    page_title="RAG 知识库问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================== 状态初始化 ====================
def init_session_state():
    """初始化 session_state"""
    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "documents" not in st.session_state:
        st.session_state.documents = []
    if "sessions" not in st.session_state:
        st.session_state.sessions = []


init_session_state()


# ==================== 侧边栏 - 文档管理 ====================
def render_document_manager():
    """渲染文档管理组件"""
    st.sidebar.header("文档管理")

    # 文件上传
    uploaded_file = st.sidebar.file_uploader(
        "上传文档",
        type=["pdf", "txt"],
        help="支持 PDF 和 TXT 格式"
    )

    if uploaded_file:
        if st.sidebar.button("确认上传", key="upload_btn"):
            with st.sidebar.spinner("正在处理文档..."):
                try:
                    result = document_service.upload_document(uploaded_file)
                    st.sidebar.success(f"上传成功: {result.get('filename', uploaded_file.name)}")
                    # 刷新文档列表
                    st.session_state.documents = document_service.get_documents()
                except APIError as e:
                    st.sidebar.error(f"上传失败: {e.message}")

    st.sidebar.divider()

    # 文档列表
    st.sidebar.subheader("已上传文档")
    if st.sidebar.button("刷新", key="refresh_docs"):
        st.session_state.documents = document_service.get_documents()

    docs = st.session_state.documents
    if not docs:
        st.sidebar.info("暂无文档")
    else:
        for doc in docs:
            with st.sidebar.container():
                col1, col2 = st.sidebar.columns([4, 1])
                with col1:
                    st.write(f"**{doc.get('filename', '未知')}**")
                    status = doc.get('status', 'unknown')
                    status_emoji = {"completed": "✅", "processing": "⏳", "failed": "❌"}.get(status, "❓")
                    st.caption(f"{status_emoji} {status} | {doc.get('chunk_count', 0)} 个片段")
                with col2:
                    if st.button("🗑️", key=f"del_doc_{doc.get('id')}"):
                        if document_service.delete_document(doc.get('id')):
                            st.session_state.documents = document_service.get_documents()
                            st.rerun()


# ==================== 侧边栏 - 会话管理 ====================
def render_session_manager():
    """渲染会话管理组件"""
    st.sidebar.divider()
    st.sidebar.header("会话历史")

    # 新建会话按钮
    if st.sidebar.button("新建会话", key="new_session"):
        st.session_state.current_session_id = None
        st.session_state.messages = []
        st.rerun()

    # 刷新会话列表
    if st.sidebar.button("刷新会话", key="refresh_sessions"):
        st.session_state.sessions = chat_service.get_sessions()

    # 会话列表
    sessions = st.session_state.sessions
    if not sessions:
        st.sidebar.info("暂无历史会话")
    else:
        for session in sessions:
            with st.sidebar.container():
                col1, col2 = st.sidebar.columns([4, 1])
                with col1:
                    title = session.get('title', '未命名会话')
                    session_id = session.get('session_id', '')
                    is_current = st.session_state.current_session_id == session_id

                    btn_type = "primary" if is_current else "secondary"
                    if st.button(
                        f"{'▶ ' if is_current else ''}{truncate_text(title, 15)}",
                        key=f"session_{session_id}",
                        type=btn_type
                    ):
                        # 切换会话
                        st.session_state.current_session_id = session_id
                        # 加载历史消息
                        history = chat_service.get_history(session_id)
                        st.session_state.messages = history.get('messages', [])
                        st.rerun()

                    st.caption(f"{format_datetime(session.get('created_at', ''))} | {session.get('message_count', 0)} 条消息")
                with col2:
                    if st.button("🗑️", key=f"del_session_{session_id}"):
                        if chat_service.delete_session(session_id):
                            if st.session_state.current_session_id == session_id:
                                st.session_state.current_session_id = None
                                st.session_state.messages = []
                            st.session_state.sessions = chat_service.get_sessions()
                            st.rerun()


# ==================== 主内容区 - 对话界面 ====================
def render_chat_interface():
    """渲染对话界面"""
    st.title("📚 RAG 知识库智能问答系统")
    st.caption("基于检索增强生成技术的企业知识库问答系统，支持多轮对话与溯源")

    # 显示当前会话状态
    if st.session_state.current_session_id:
        st.info(f"当前会话: {st.session_state.current_session_id[:8]}...")
    else:
        st.info("新会话模式")

    st.divider()

    # 显示消息历史
    messages = st.session_state.messages
    if not messages:
        st.markdown("""
        ### 👋 欢迎使用知识库问答系统

        **使用说明：**
        1. 在左侧上传文档（PDF/TXT）
        2. 等待文档处理完成
        3. 在下方输入框提问
        4. 系统将基于知识库生成答案并展示来源

        **提示：** 系统支持多轮对话，会记住上下文哦！
        """)
    else:
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')

            if role == 'user':
                with st.chat_message("user", avatar="🧑"):
                    st.write(content)
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.write(content)

                    # 显示来源
                    sources = msg.get('sources', [])
                    if sources:
                        with st.expander(f"📖 引用来源 ({len(sources)} 条)"):
                            for i, source in enumerate(sources[:config.MAX_DISPLAY_SOURCES], 1):
                                st.markdown(f"**来源 {i}: {source.get('document_name', '未知文档')}**")
                                if source.get('page'):
                                    st.caption(f"第 {source.get('page')} 页 | 相似度: {source.get('score', 0):.2f}")
                                else:
                                    st.caption(f"相似度: {source.get('score', 0):.2f}")
                                st.text(truncate_text(source.get('content', ''), 300))
                                st.divider()

    # 输入框
    if prompt := st.chat_input("请输入您的问题..."):
        # 显示用户消息
        with st.chat_message("user", avatar="🧑"):
            st.write(prompt)

        # 添加到消息列表
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 调用后端 API
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("思考中..."):
                try:
                    result = chat_service.query(
                        question=prompt,
                        session_id=st.session_state.current_session_id
                    )

                    answer = result.get('answer', '抱歉，未能生成答案')
                    sources = result.get('sources', [])
                    session_id = result.get('session_id')

                    # 更新当前会话 ID
                    if session_id and not st.session_state.current_session_id:
                        st.session_state.current_session_id = session_id

                    # 显示答案
                    st.write(answer)

                    # 显示来源
                    if sources:
                        with st.expander(f"📖 引用来源 ({len(sources)} 条)"):
                            for i, source in enumerate(sources[:config.MAX_DISPLAY_SOURCES], 1):
                                st.markdown(f"**来源 {i}: {source.get('document_name', '未知文档')}**")
                                if source.get('page'):
                                    st.caption(f"第 {source.get('page')} 页 | 相似度: {source.get('score', 0):.2f}")
                                else:
                                    st.caption(f"相似度: {source.get('score', 0):.2f}")
                                st.text(truncate_text(source.get('content', ''), 300))
                                st.divider()

                    # 添加到消息列表
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except APIError as e:
                    error_msg = f"抱歉，发生错误: {e.message}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": []
                    })


# ==================== 主函数 ====================
def main():
    """主函数"""
    # 渲染侧边栏
    render_document_manager()
    render_session_manager()

    # 渲染主内容区
    render_chat_interface()


if __name__ == "__main__":
    main()
