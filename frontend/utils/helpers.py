"""
工具函数
"""
from datetime import datetime


def format_datetime(dt_str: str) -> str:
    """格式化日期时间"""
    if not dt_str:
        return ""
    try:
        dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except:
        return dt_str


def truncate_text(text: str, max_length: int = 100) -> str:
    """截断文本"""
    if not text:
        return ""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
