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

    # 超时设置
    UPLOAD_TIMEOUT: int = int(os.getenv("UPLOAD_TIMEOUT", "300"))
    QUERY_TIMEOUT: int = int(os.getenv("QUERY_TIMEOUT", "60"))

    # 显示设置
    MAX_DISPLAY_SOURCES: int = int(os.getenv("MAX_DISPLAY_SOURCES", "3"))


config = Config()
