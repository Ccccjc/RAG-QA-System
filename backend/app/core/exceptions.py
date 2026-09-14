"""
异常体系（Exception Layer）
==========================

定义 RAG 系统统一的异常层次，业务代码抛业务异常，
由 FastAPI 全局异常处理器统一转成 HTTP 响应。

层次结构
--------
    RAGException                —— 所有业务异常的基类
    ├── DocumentNotFoundException   404
    ├── DocumentUploadException     400
    ├── SessionNotFoundException    404
    ├── VectorStoreException        500
    ├── LLMException                502（上游模型服务故障）
    ├── EmbeddingException          502
    ├── AgentMaxStepsException      500
    └── AgentToolException          500

设计约定
--------
- 业务异常携带 `code`（机器可读的错误码）与 `message`（人类可读的描述）
- `status_code` 由异常类自己声明，避免在转换函数里堆一串 if-elif
- `rag_exception_to_http()` 负责把业务异常转成 JSON 响应；
  未捕获的兜底异常由全局 handler 统一转 500，绝不把堆栈抛给前端
"""
from __future__ import annotations

from typing import Any

from fastapi import status
from fastapi.responses import JSONResponse


class RAGException(Exception):
    """
    RAG 系统业务异常基类

    Attributes:
        message: 人类可读的错误描述
        code: 机器可读的错误码（前端据此做分支处理）
        status_code: 映射到的 HTTP 状态码
        detail: 可选的附加上下文（如原始异常信息）
    """

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_code: str = "RAG_ERROR"

    def __init__(
        self,
        message: str,
        code: str | None = None,
        detail: Any = None,
    ) -> None:
        self.message = message
        self.code = code or self.default_code
        self.detail = detail
        super().__init__(self.message)

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class DocumentNotFoundException(RAGException):
    """文档不存在"""

    status_code = status.HTTP_404_NOT_FOUND
    default_code = "DOCUMENT_NOT_FOUND"

    def __init__(self, document_id: int) -> None:
        super().__init__(message=f"文档不存在: id={document_id}")
        self.document_id = document_id


class DocumentUploadException(RAGException):
    """文档上传/处理失败"""

    status_code = status.HTTP_400_BAD_REQUEST
    default_code = "DOCUMENT_UPLOAD_ERROR"

    def __init__(self, message: str = "文档上传失败", detail: Any = None) -> None:
        super().__init__(message=message, detail=detail)


class DocumentTypeNotSupportedException(RAGException):
    """不支持的文件类型"""

    status_code = status.HTTP_400_BAD_REQUEST
    default_code = "DOCUMENT_TYPE_NOT_SUPPORTED"

    def __init__(self, filename: str, allowed: Any = None) -> None:
        suffix = ", ".join(sorted(allowed)) if allowed else "未知"
        super().__init__(
            message=f"不支持的文件类型: {filename}（仅支持 {suffix}）",
        )


class SessionNotFoundException(RAGException):
    """会话不存在"""

    status_code = status.HTTP_404_NOT_FOUND
    default_code = "SESSION_NOT_FOUND"

    def __init__(self, session_id: str) -> None:
        super().__init__(message=f"会话不存在: {session_id}")
        self.session_id = session_id


class VectorStoreException(RAGException):
    """向量库操作失败"""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_code = "VECTOR_STORE_ERROR"

    def __init__(self, message: str = "向量库操作失败", detail: Any = None) -> None:
        super().__init__(message=message, detail=detail)


class LLMException(RAGException):
    """
    LLM 调用失败。

    映射为 502 Bad Gateway：这不是本服务的错，是上游模型服务不可用。
    区分 500 与 502 对运维定位问题很关键。
    """

    status_code = status.HTTP_502_BAD_GATEWAY
    default_code = "LLM_ERROR"

    def __init__(self, message: str = "大模型调用失败", detail: Any = None) -> None:
        super().__init__(message=message, detail=detail)


class EmbeddingException(RAGException):
    """Embedding 向量化失败"""

    status_code = status.HTTP_502_BAD_GATEWAY
    default_code = "EMBEDDING_ERROR"

    def __init__(self, message: str = "文本向量化失败", detail: Any = None) -> None:
        super().__init__(message=message, detail=detail)


class ProviderNotConfiguredException(RAGException):
    """模型供应商未配置 API Key"""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_code = "PROVIDER_NOT_CONFIGURED"

    def __init__(self, provider: str) -> None:
        super().__init__(
            message=(
                f"模型供应商 '{provider}' 未配置有效的 API Key，"
                f"请在 .env 中配置后重启服务；当前将以 Mock 模式运行。"
            )
        )


class AgentMaxStepsException(RAGException):
    """Agent 超过最大推理步数（仅用于记录，不中断流程）"""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_code = "AGENT_MAX_STEPS"

    def __init__(self, steps: int) -> None:
        super().__init__(message=f"Agent 推理步数达到上限 {steps}，已强制生成答案")
        self.steps = steps


class AgentToolException(RAGException):
    """工具调用失败（工具内部已降级为错误文本，此处仅用于显式抛出场景）"""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_code = "AGENT_TOOL_ERROR"

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(message=f"工具 '{tool_name}' 调用失败: {reason}")


# --------------------------------------------------------------------------- #
# 转换
# --------------------------------------------------------------------------- #

def rag_exception_to_http(exc: RAGException) -> JSONResponse:
    """
    把业务异常转换为 JSON HTTP 响应。

    **为什么返回 JSONResponse 而非 HTTPException？**
    FastAPI 的异常处理器（exception_handler）必须返回一个 `Response` 对象
    （或可调用的 ASGI app），而 `HTTPException` 实例本身**不是** Response、
    也不可调用。旧实现 return 一个 HTTPException 实例，在 fastapi 0.141
    下会被 starlette 尝试 `await response(...)` 而抛
    `TypeError: 'HTTPException' object is not callable`，最终所有业务异常
    都被兜底 handler 吞成 500。

    这里直接返回 JSONResponse，既能精确控制响应体，也符合异常处理器的契约。

    响应体保持与旧版一致的结构，并额外在顶层补 `message` 字段：
        {"detail": {"code": ..., "message": ..., "detail": ...}, "message": "..."}

    顶层 `message` 是给前端 APIClient._handle_response 用的：
    它读 `data.get("message", data.get("detail", ...))`，旧实现返回的
    错误体只有 detail，前端会把整个 dict 当作错误消息显示。补上顶层
    message 后，前端能直接取到可读的错误描述，无需改前端代码。
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": {
                "code": exc.code,
                "message": exc.message,
                "detail": exc.detail,
            },
            "message": exc.message,
        },
    )
