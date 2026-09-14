"""
API 客户端封装
"""
import requests
from typing import Any, Dict, Iterator, Optional

from utils.config import config


class APIClient:
    """API 客户端基类"""

    def __init__(self):
        self.base_url = config.API_BASE_URL
        self.timeout = 30
        self.headers = self._build_headers()

    @staticmethod
    def _build_headers() -> Dict[str, str]:
        """构建请求头（若配置了 AUTH_TOKEN 则携带 Bearer 鉴权）"""
        if config.AUTH_TOKEN:
            return {"Authorization": f"Bearer {config.AUTH_TOKEN}"}
        return {}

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
                headers=self.headers,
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
                headers=self.headers,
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
                headers=self.headers,
                timeout=self.timeout
            )
            return self._handle_response(response)
        except requests.exceptions.ConnectionError:
            raise APIError("无法连接到服务器，请检查后端是否启动")
        except requests.exceptions.Timeout:
            raise APIError("请求超时，请稍后重试")

    def stream_post(
        self,
        endpoint: str,
        json: Optional[Dict] = None,
        timeout: Optional[int] = None,
    ) -> Iterator[str]:
        """
        发起 SSE 请求，逐条产出 data 负载（已剥离 `data: ` 前缀与 `[DONE]` 结束帧）

        产出的是**字符串**，调用方需自行 `json.loads`。

        注意：`text/event-stream` 响应不带 charset，requests 会退化成
        ISO-8859-1，直接 `iter_lines(decode_unicode=True)` 会把中文解成乱码，
        因此这里显式指定 utf-8（后端用 ensure_ascii=False 输出原始中文）。
        """
        try:
            response = requests.post(
                self._get_url(endpoint),
                json=json,
                headers=self.headers,
                timeout=timeout or self.timeout,
                stream=True,
            )
        except requests.exceptions.ConnectionError:
            raise APIError("无法连接到服务器，请检查后端是否启动")
        except requests.exceptions.Timeout:
            raise APIError("请求超时，请稍后重试")

        # 非流式错误（4xx/5xx）：此时响应体是普通 JSON，按常规错误处理
        if response.status_code >= 400:
            try:
                body = response.json()
                message = body.get("message", body.get("detail", "请求失败"))
            except ValueError:
                message = "请求失败"
            response.close()
            raise APIError(str(message), response.status_code)

        response.encoding = "utf-8"
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
                yield payload
        except requests.exceptions.Timeout:
            raise APIError("流式响应超时，请稍后重试")
        finally:
            response.close()


class APIError(Exception):
    """API 错误"""

    def __init__(self, message: str, status_code: int = None):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


# 全局客户端实例
api_client = APIClient()
