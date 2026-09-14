"""
LLM 调用层（LLM Layer）
======================

对外暴露统一的 LLM 协议与实现。
业务代码请从 `app.ai.llm_factory` 获取实例，而非直接 import 具体实现。
"""
from app.ai.llm.base import BaseLLM
from app.ai.llm.openai_compatible import OpenAICompatibleLLM

__all__ = ["BaseLLM", "OpenAICompatibleLLM"]
