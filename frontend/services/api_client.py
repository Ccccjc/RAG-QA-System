"""
API 客户端封装
"""
import requests
from typing import Optional, Dict, Any

from utils.config import config


class APIClient:
    """API 客户端基类"""

    def __init__(self):
        self.base_url = config.API_BASE_URL
        self.timeout = 30

    def _get_url(self, endpoint: str) -> str:
        """构建完整 URL"""
        return f"{self.base_url}{endpoint}"

    def _handle_response(self, response: requests.Response) -> Dict[str, Any]:
        """处理响应"""
        try:
            data = response.json()
            if response.status_code >= 400:
                error_msg = data.get("message", data.get("detail", "请求失败"))
                raise APIError(error_msg, response.status_code)
            return data
        except requests.JSONDecodeError:
            raise APIError("响应格式错误", response.status_code)

    def get(self, endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        """GET 请求"""
        try:
            response = requests.get(
                self._get_url(endpoint),
                params=params,
                timeout=self.timeout
            )
            return self._handle_response(response)
        except requests.exceptions.ConnectionError:
            raise APIError("无法连接到服务器，请检查后端是否启动")
        except requests.exceptions.Timeout:
            raise APIError("请求超时，请稍后重试")

    def post(self, endpoint: str, data: Optional[Dict] = None,
             json: Optional[Dict] = None, files: Optional[Dict] = None,
             timeout: Optional[int] = None) -> Dict[str, Any]:
        """POST 请求"""
        try:
            response = requests.post(
                self._get_url(endpoint),
                data=data,
                json=json,
                files=files,
                timeout=timeout or self.timeout
            )
            return self._handle_response(response)
        except requests.exceptions.ConnectionError:
            raise APIError("无法连接到服务器，请检查后端是否启动")
        except requests.exceptions.Timeout:
            raise APIError("请求超时，请稍后重试")

    def delete(self, endpoint: str) -> Dict[str, Any]:
        """DELETE 请求"""
        try:
            response = requests.delete(
                self._get_url(endpoint),
                timeout=self.timeout
            )
            return self._handle_response(response)
        except requests.exceptions.ConnectionError:
            raise APIError("无法连接到服务器，请检查后端是否启动")
        except requests.exceptions.Timeout:
            raise APIError("请求超时，请稍后重试")


class APIError(Exception):
    """API 错误"""

    def __init__(self, message: str, status_code: int = None):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


# 全局客户端实例
api_client = APIClient()
