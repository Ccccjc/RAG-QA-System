"""
异常定义
"""
from fastapi import HTTPException, status


class RAGException(Exception):
    """RAG 系统基础异常"""

    def __init__(self, message: str, code: str = "RAG_ERROR"):
        self.message = message
        self.code = code
        super().__init__(self.message)


class DocumentNotFoundException(RAGException):
    """文档不存在异常"""

    def __init__(self, document_id: int):
        super().__init__(
            message=f"Document with id {document_id} not found",
            code="DOCUMENT_NOT_FOUND"
        )


class DocumentUploadException(RAGException):
    """文档上传异常"""

    def __init__(self, message: str = "Document upload failed"):
        super().__init__(message=message, code="DOCUMENT_UPLOAD_ERROR")


class VectorStoreException(RAGException):
    """向量存储异常"""

    def __init__(self, message: str = "Vector store operation failed"):
        super().__init__(message=message, code="VECTOR_STORE_ERROR")


class LLMException(RAGException):
    """LLM 调用异常"""

    def __init__(self, message: str = "LLM call failed"):
        super().__init__(message=message, code="LLM_ERROR")


class SessionNotFoundException(RAGException):
    """会话不存在异常"""

    def __init__(self, session_id: str):
        super().__init__(
            message=f"Session {session_id} not found",
            code="SESSION_NOT_FOUND"
        )


class AgentMaxStepsException(RAGException):
    """Agent 超过最大推理步数"""

    def __init__(self, steps: int):
        super().__init__(
            message=f"Agent exceeded maximum steps ({steps}), forced termination",
            code="AGENT_MAX_STEPS"
        )


class AgentToolException(RAGException):
    """工具调用失败"""

    def __init__(self, tool_name: str, reason: str):
        super().__init__(
            message=f"Tool '{tool_name}' call failed: {reason}",
            code="AGENT_TOOL_ERROR"
        )


# HTTP 异常转换
def rag_exception_to_http(exc: RAGException) -> HTTPException:
    """将 RAG 异常转换为 HTTP 异常"""
    status_map = {
        "DOCUMENT_NOT_FOUND": status.HTTP_404_NOT_FOUND,
        "SESSION_NOT_FOUND": status.HTTP_404_NOT_FOUND,
    }
    http_status = status_map.get(exc.code, status.HTTP_500_INTERNAL_SERVER_ERROR)
    return HTTPException(
        status_code=http_status,
        detail={"code": exc.code, "message": exc.message}
    )
