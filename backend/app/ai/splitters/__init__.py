"""
切分器模块
"""
from app.ai.splitters.recursive_splitter import (
    RecursiveTextSplitter,
    make_chunk_id,
)

__all__ = ["RecursiveTextSplitter", "make_chunk_id"]
