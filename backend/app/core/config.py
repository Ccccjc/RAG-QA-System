"""
应用配置管理

配置优先级：环境变量 > .env 文件 > 默认值
敏感信息（API Key）请在 .env 文件中配置
"""
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional
import os


class Settings(BaseSettings):
    """应用配置"""

    # ==================== 应用配置 ====================
    APP_NAME: str = "RAG Knowledge Base API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    API_PREFIX: str = "/api/v1"

    # ==================== 数据库配置 ====================
    DATABASE_TYPE: str = "sqlite"  # sqlite 或 mysql
    MYSQL_HOST: str = "localhost"
    MYSQL_PORT: int = 3306
    MYSQL_USER: str = "root"
    MYSQL_PASSWORD: str = ""
    MYSQL_DATABASE: str = "rag_knowledge"
    SQLITE_DB_PATH: str = "./data/rag_knowledge.db"

    @property
    def DATABASE_URL(self) -> str:
        if self.DATABASE_TYPE == "sqlite":
            os.makedirs(os.path.dirname(self.SQLITE_DB_PATH), exist_ok=True)
            return f"sqlite+aiosqlite:///{self.SQLITE_DB_PATH}"
        return f"mysql+aiomysql://{self.MYSQL_USER}:{self.MYSQL_PASSWORD}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"

    # ==================== Redis 配置 ====================
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: Optional[str] = None
    REDIS_DB: int = 0

    @property
    def REDIS_URL(self) -> str:
        if self.REDIS_PASSWORD:
            return f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    # ==================== 存储配置 ====================
    CHROMA_PERSIST_DIR: str = "./vector_db"
    UPLOAD_DIR: str = "./data/uploads"

    # ==================== LLM 提供商配置 ====================
    # LLM 提供商: zhipu / qwen
    LLM_PROVIDER: str = "zhipu"
    # Embedding 提供商: zhipu / qwen，None 表示跟随 LLM_PROVIDER
    EMBEDDING_PROVIDER: Optional[str] = None

    # ==================== 智谱 AI 配置 ====================
    ZHIPU_API_KEY: Optional[str] = None  # 请在 .env 中配置
    ZHIPU_MODEL: str = "glm-4"
    ZHIPU_EMBEDDING_MODEL: str = "embedding-2"

    # ==================== 通义千问配置 ====================
    DASHSCOPE_API_KEY: Optional[str] = None  # 请在 .env 中配置
    QWEN_MODEL: str = "qwen-plus"
    QWEN_EMBEDDING_MODEL: str = "text-embedding-v2"

    # ==================== RAG 配置 ====================
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    RETRIEVE_TOP_K: int = 5
    MIN_SIMILARITY_THRESHOLD: float = 0.3  # 低于此分数的检索结果将被过滤

    # ==================== 对话配置 ====================
    MAX_HISTORY_LENGTH: int = 10
    SESSION_EXPIRE_SECONDS: int = 3600

    # ==================== Agent 配置 ====================
    AGENT_MAX_STEPS: int = 5           # ReAct 最大推理步数
    AGENT_COMPRESS_THRESHOLD: int = 8  # 情节记忆压缩触发阈值（消息条数）

    # ==================== 安全配置 ====================
    SECRET_KEY: str = "change-this-secret-key-in-production"
    ACCESS_TOKEN_EXPIRE_HOURS: int = 24

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """获取配置单例"""
    return Settings()


settings = get_settings()
