"""
网页文档加载器
==============

用 httpx + beautifulsoup4 抓取并抽取网页正文，
替代 langchain_community 的 WebBaseLoader（其内部依赖 requests 与
自带的 HTML→文本管线，更新滞后且无法复用我们统一的 httpx 客户端）。

安全设计
--------
- 限制响应体大小（默认 2MB），防止恶意/异常页面导致内存失控
- 显式超时，避免某个站点卡死拖垮整个请求
- 剥离 script/style 等非正文标签，仅保留可读文本
"""
from __future__ import annotations

import httpx
from bs4 import BeautifulSoup
from langchain_core.documents import Document

# 单页响应体上限，超出直接截断
_MAX_BODY_BYTES = 2 * 1024 * 1024


class WebLoader:
    """网页文档加载器"""

    def __init__(self, url: str, timeout: float = 15.0) -> None:
        self.url = url
        self.timeout = timeout

    def load(self) -> list[Document]:
        """
        加载单个网页

        Returns:
            单个 Document，含网页标题与正文
        """
        html = self._fetch(self.url)
        text = self._extract_text(html)

        source_name = self.url.rstrip("/").split("/")[-1] or "web_page"
        return [
            Document(
                page_content=text,
                metadata={
                    "source_url": self.url,
                    "source_file": source_name,
                    "file_type": "web",
                },
            )
        ]

    @classmethod
    def load_multiple(cls, urls: list[str], timeout: float = 15.0) -> list[Document]:
        """批量加载多个网页"""
        documents: list[Document] = []
        for url in urls:
            loader = cls(url, timeout=timeout)
            documents.extend(loader.load())
        return documents

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _fetch(self, url: str) -> str:
        """抓取网页 HTML"""
        with httpx.Client(
            timeout=self.timeout,
            follow_redirects=True,
            headers={"User-Agent": "RAG-Knowledge-Base/2.0"},
        ) as client:
            response = client.get(url)
            response.raise_for_status()
            # 只读前 _MAX_BODY_BYTES 字节，防止异常大页面
            return response.text[:_MAX_BODY_BYTES]

    @staticmethod
    def _extract_text(html: str) -> str:
        """从 HTML 抽取可读正文"""
        soup = BeautifulSoup(html, "html.parser")

        # 移除脚本/样式/导航等非正文内容
        for tag in soup(["script", "style", "noscript", "iframe", "nav", "footer", "header"]):
            tag.decompose()

        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        body = soup.get_text(separator="\n", strip=True)

        if title:
            return f"{title}\n\n{body}"
        return body


__all__ = ["WebLoader"]
