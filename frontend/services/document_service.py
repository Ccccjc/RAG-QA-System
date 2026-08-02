"""
文档相关 API 服务
"""
from typing import List, Dict, Any
import streamlit as st

from services.api_client import api_client, APIError
from utils.config import config


class DocumentService:
    """文档服务"""

    def get_documents(self) -> List[Dict[str, Any]]:
        """
        获取文档列表

        Returns:
            文档列表
        """
        try:
            response = api_client.get("/documents")
            return response.get("data", {}).get("documents", [])
        except APIError as e:
            st.error(f"获取文档列表失败: {e.message}")
            return []

    def upload_document(self, uploaded_file) -> Dict[str, Any]:
        """
        上传文档

        Args:
            uploaded_file: Streamlit 上传的文件对象

        Returns:
            上传结果
        """
        try:
            files = {
                "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
            }
            response = api_client.post(
                "/documents/upload",
                files=files,
                timeout=config.UPLOAD_TIMEOUT
            )
            return response.get("data", {})
        except APIError as e:
            raise e

    def delete_document(self, doc_id: int) -> bool:
        """
        删除文档

        Args:
            doc_id: 文档 ID

        Returns:
            是否成功
        """
        try:
            api_client.delete(f"/documents/{doc_id}")
            return True
        except APIError as e:
            st.error(f"删除文档失败: {e.message}")
            return False


# 全局服务实例
document_service = DocumentService()
