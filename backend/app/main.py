"""
应用入口（Entry Point）
======================

FastAPI 应用装配：生命周期、中间件、异常处理、路由注册。

相比旧版的改进
--------------
1. **结构化日志**：用 logging 替代 print，日志级别随 DEBUG 切换
2. **lifespan 里初始化数据库**：启动时自动建表，
   不再要求用户先手动跑 init_db.py（保留脚本供显式重建）
3. **全局兜底异常处理**：捕获未预期的 Exception 统一转 500，
   避免把堆栈细节泄露给前端
4. **关闭时释放资源**：释放数据库引擎连接池
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import api_router
from app.api.middleware import LoggingMiddleware
from app.core.config import settings
from app.core.exceptions import RAGException, rag_exception_to_http
from app.core.logging import get_logger, setup_logging
from app.db.session import dispose_engine, init_db

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动建表、关闭释放资源"""
    setup_logging()
    logger.info("%s v%s 启动中...", settings.APP_NAME, settings.APP_VERSION)

    # 启动期安全自检：启用鉴权却沿用默认 SECRET_KEY 时，
    # 生产模式直接拒绝启动，开发模式打印醒目告警
    settings.assert_secure()

    # 启动时自动建表（幂等）；失败仅告警，不阻断启动，
    # 避免「数据库暂不可用」时服务直接起不来
    try:
        await init_db()
        logger.info("数据库表就绪")
    except Exception as exc:  # noqa: BLE001
        logger.warning("启动时建表失败（服务仍将启动）: %s", exc)

    yield

    await dispose_engine()
    logger.info("%s 已关闭", settings.APP_NAME)


def create_app() -> FastAPI:
    """创建 FastAPI 应用"""
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="基于 RAG 的企业知识库智能问答系统 API",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS（生产环境应把 allow_origins 收敛为具体域名）
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOW_ORIGINS_LIST,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 日志中间件
    app.add_middleware(LoggingMiddleware)

    # 业务异常 → HTTP 响应
    @app.exception_handler(RAGException)
    async def rag_exception_handler(request: Request, exc: RAGException):
        return rag_exception_to_http(exc)

    # 参数校验异常：返回更友好的 422（默认行为），此处保留结构化输出
    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "detail": {"code": "VALIDATION_ERROR", "message": "请求参数校验失败", "detail": exc.errors()},
                # 顶层 message 供前端 APIClient 直接展示，无需改前端代码
                "message": "请求参数校验失败",
            },
        )

    # 兜底异常：未捕获的 Exception 统一转 500
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("未处理异常: %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": {"code": "INTERNAL_ERROR", "message": "服务器内部错误", "detail": None},
                # 顶层 message 供前端 APIClient 直接展示
                "message": "服务器内部错误",
            },
        )

    # 注册路由
    app.include_router(api_router, prefix=settings.API_PREFIX)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
    )
