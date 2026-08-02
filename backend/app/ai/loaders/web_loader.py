"""
网页文档加载器
"""
from typing import List
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document


class WebLoader:
    """网页文档加载器"""

    def __init__(self, url: str):
        self.url = url

    def load(self) -> List[Document]:
        """
        加载网页内容

        Returns:
            Document 列表
        """
        loader = WebBaseLoader(self.url)
        documents = loader.load()

        # 添加元数据
        for doc in documents:
            doc.metadata["source_url"] = self.url
            doc.metadata["source_file"] = self.url.split("/")[-1] or "web_page"
            doc.metadata["file_type"] = "web"

        return documents

    @staticmethod
    def load_multiple(urls: List[str]) -> List[Document]:
        """批量加载多个网页"""
        loader = WebBaseLoader(urls)
        documents = loader.load()

        for i, doc in enumerate(documents):
            doc.metadata["source_url"] = urls[i]
            doc.metadata["source_file"] = urls[i].split("/")[-1] or "web_page"
            doc.metadata["file_type"] = "web"

        return documents
