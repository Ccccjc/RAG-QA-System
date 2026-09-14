"""
配置管理
"""
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class Config:
    """应用配置"""

    # API 配置
    API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

    # 鉴权 Token（后端启用鉴权 AUTH_ENABLED=True 时填写，通过 /auth/login 获取）
    AUTH_TOKEN: str = os.getenv("AUTH_TOKEN", "")

    # 超时设置
    UPLOAD_TIMEOUT: int = int(os.getenv("UPLOAD_TIMEOUT", "300"))
    QUERY_TIMEOUT: int = int(os.getenv("QUERY_TIMEOUT", "60"))
    # Agent 一次问答可能跑多轮推理，超时更宽松
    AGENT_TIMEOUT: int = int(os.getenv("AGENT_TIMEOUT", "180"))

    # 显示设置
    MAX_DISPLAY_SOURCES: int = int(os.getenv("MAX_DISPLAY_SOURCES", "3"))


config = Config()
