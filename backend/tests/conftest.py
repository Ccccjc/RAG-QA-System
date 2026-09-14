"""
pytest 全局配置

把 backend/ 根目录加入 sys.path，保证在任何目录下执行 pytest 都能导入 app 包。
（pytest.ini 里的 pythonpath 只在 rootdir 正确时生效，这里补一道保险。）
"""
import os
import sys

import pytest

BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)


@pytest.fixture(autouse=True)
def _force_mock_llm(monkeypatch):
    """
    所有测试一律强制 Mock 模式

    开发机的 .env 里可能配了真实 API Key，若不隔离，任何走到 LLM 的用例
    （如 /agent/query）都会发起**真实的付费外部调用**，且结果不可复现。
    这里把两家厂商的 Key 都替换成占位符，让 Mock 判定稳定为真。

    需要验证真实调用的场景应显式覆盖本夹具，而不是依赖环境变量。
    """
    from app.core.config import settings

    for field in ("ZHIPU_API_KEY", "DASHSCOPE_API_KEY"):
        monkeypatch.setattr(settings, field, "your_api_key_here", raising=False)

