"""
配置层（Config Layer）
=====================

全应用唯一的参数来源。所有模型参数、向量库参数、文件路径、密钥均集中在此，
业务代码不得再散落魔法值或直接从 os.environ 读取。

设计要点
--------
1. **基于 pydantic-settings 2.x**
   使用 `SettingsConfigDict`（旧版 `class Config` 已废弃），
   「环境变量 > .env 文件 > 默认值」的优先级由框架保证。

2. **路径锚定到项目根，而非当前工作目录**
   旧实现中 `UPLOAD_DIR="./data/uploads"`、`CHROMA_PERSIST_DIR="./vector_db"`
   都是相对路径，解析结果取决于 uvicorn 从哪个目录启动。
   换个目录启动服务，上传的文件和向量库就会静默地换一个位置，
   表现为「文档明明上传成功了，检索却查不到」。
   这里所有相对路径统一以 backend/ 根目录为锚点解析为绝对路径。

3. **.env 按绝对路径加载**
   同理，`env_file=".env"` 只有在 CWD 恰好是 backend/ 时才生效，
   这里显式指向 `BACKEND_ROOT / ".env"`。

4. **保留全部旧环境变量名**
   这是刻意为之：升级依赖不应该强迫用户重写 .env。
   新增的配置项都带默认值，不配置也能跑。
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# 视为「不安全」的密钥取值：默认占位符与常见弱口令。
# 启用鉴权却沿用这些值时，JWT 可被任意伪造。
_INSECURE_SECRET_KEYS = frozenset(
    {
        "",
        "change-this-secret-key-in-production",
        "change_me",
        "changeme",
        "secret",
        "your-secret-key",
    }
)

# backend/ 根目录
# config.py 位于 backend/app/core/config.py
#   parents[0] = backend/app/core
#   parents[1] = backend/app
#   parents[2] = backend
BACKEND_ROOT: Path = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """
    把可能为相对路径的配置值解析为绝对路径。

    相对路径一律以 BACKEND_ROOT 为基准，而不是进程的当前工作目录，
    这样无论从哪个目录启动 uvicorn，数据目录都指向同一处。
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (BACKEND_ROOT / p).resolve()


class Settings(BaseSettings):
    """应用配置（字段名即环境变量名，大小写不敏感）"""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ==================================================================== #
    # 应用配置
    # ==================================================================== #
    APP_NAME: str = "RAG Knowledge Base API"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = True
    API_PREFIX: str = "/api/v1"
    # CORS 允许的来源列表（逗号分隔），"*" 表示全部放开（仅建议开发环境）
    CORS_ALLOW_ORIGINS: str = "*"

    @property
    def CORS_ALLOW_ORIGINS_LIST(self) -> list[str]:
        """解析 CORS 来源列表"""
        raw = self.CORS_ALLOW_ORIGINS.strip()
        if raw == "*":
            return ["*"]
        return [o.strip() for o in raw.split(",") if o.strip()]

    # ==================================================================== #
    # 数据库配置
    # ==================================================================== #
    DATABASE_TYPE: Literal["sqlite", "mysql"] = "sqlite"
    MYSQL_HOST: str = "localhost"
    MYSQL_PORT: int = 3306
    MYSQL_USER: str = "root"
    MYSQL_PASSWORD: str = ""
    MYSQL_DATABASE: str = "rag_knowledge"
    SQLITE_DB_PATH: str = "./data/rag_knowledge.db"

    # 连接池参数（旧版写死在 deps.py，这里提升为配置项）
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_RECYCLE_SECONDS: int = 1800
    DB_ECHO: bool = False

    @property
    def DATABASE_URL(self) -> str:
        """异步数据库连接串"""
        if self.DATABASE_TYPE == "sqlite":
            db_path = resolve_path(self.SQLITE_DB_PATH)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite+aiosqlite:///{db_path.as_posix()}"
        return (
            f"mysql+aiomysql://{self.MYSQL_USER}:{self.MYSQL_PASSWORD}"
            f"@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"
        )

    # ==================================================================== #
    # Redis 缓存配置
    # ==================================================================== #
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: Optional[str] = None
    REDIS_DB: int = 0

    # 缓存总开关。Redis 不可用时代码会自动降级为「不缓存」，不阻断主流程。
    REDIS_ENABLED: bool = True
    REDIS_SOCKET_TIMEOUT: float = 0.5          # 单次读写超时（秒）
    REDIS_CONNECT_TIMEOUT: float = 0.5         # 连接超时（秒）
    REDIS_EMBEDDING_TTL: int = 7 * 24 * 3600   # Embedding 缓存有效期（秒）
    # 连续失败多少次后熔断；熔断期间不再尝试连接，避免每个请求都白等一个超时
    REDIS_FAILURE_THRESHOLD: int = 3
    REDIS_COOLDOWN_SECONDS: int = 60

    @property
    def REDIS_URL(self) -> str:
        """Redis 连接串（供容器部署或外部监控使用）"""
        if self.REDIS_PASSWORD:
            return (
                f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}"
                f":{self.REDIS_PORT}/{self.REDIS_DB}"
            )
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    # ==================================================================== #
    # 存储配置
    # ==================================================================== #
    CHROMA_PERSIST_DIR: str = "./vector_db"
    CHROMA_COLLECTION_NAME: str = "rag_knowledge"
    UPLOAD_DIR: str = "./data/uploads"
    MAX_UPLOAD_SIZE: int = 20 * 1024 * 1024    # 单文件上限（字节），默认 20MB
    ALLOWED_UPLOAD_EXTENSIONS: str = "pdf,txt,docx,md"

    @property
    def CHROMA_PERSIST_PATH(self) -> Path:
        """Chroma 持久化目录（绝对路径，自动创建）"""
        p = resolve_path(self.CHROMA_PERSIST_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def UPLOAD_PATH(self) -> Path:
        """上传目录（绝对路径，自动创建）"""
        p = resolve_path(self.UPLOAD_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def ALLOWED_EXTENSIONS(self) -> frozenset[str]:
        """允许上传的扩展名集合"""
        return frozenset(
            ext.strip().lower().lstrip(".")
            for ext in self.ALLOWED_UPLOAD_EXTENSIONS.split(",")
            if ext.strip()
        )

    # ==================================================================== #
    # 模型供应商配置
    # 可选值见 app/ai/providers.py 的 PROVIDERS 注册表
    # ==================================================================== #
    LLM_PROVIDER: str = "zhipu"
    # Embedding 供应商；留空表示跟随 LLM_PROVIDER
    EMBEDDING_PROVIDER: Optional[str] = None
    # Mock 模式占位向量的维度；留空表示沿用该 provider 的默认维度
    # （见 providers.py 的 PROVIDERS，qwen 1536 / zhipu 1024）。
    #
    # 为什么需要它：**真实向量维度由「模型」决定，而不是由「provider」决定**。
    # 同一个 provider 换一个 embedding 模型，维度就可能变（例如 qwen 下
    # text-embedding-v2 = 1536 而 text-embedding-v4 = 1024）。而 Mock 模式不调
    # 外部接口、拿不到真实维度，只能用这个常量占位。若它与实际模型不一致，
    # 就会出现「无 Key 时建的索引」与「有 Key 时查的索引」维度不匹配：
    #   InvalidArgumentError: Collection expecting embedding with dimension of
    #   X, got Y
    # 所以换 embedding 模型时，这里要跟着改（另外真实模式换模型必须重建索引）。
    EMBEDDING_DIMENSION: Optional[int] = None

    # ---- 智谱 AI（OpenAI 兼容端点）----
    ZHIPU_API_KEY: Optional[str] = None
    ZHIPU_BASE_URL: str = "https://open.bigmodel.cn/api/paas/v4"
    ZHIPU_MODEL: str = "glm-4"
    ZHIPU_EMBEDDING_MODEL: str = "embedding-2"

    # ---- 阿里云百炼 / 通义千问（OpenAI 兼容端点）----
    DASHSCOPE_API_KEY: Optional[str] = None
    QWEN_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    QWEN_MODEL: str = "qwen-plus"
    QWEN_EMBEDDING_MODEL: str = "text-embedding-v2"

    # ==================================================================== #
    # LLM 调用参数
    # ==================================================================== #
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 2048
    LLM_TIMEOUT_SECONDS: float = 60.0
    LLM_MAX_RETRIES: int = 3                   # 重试次数上限，超出后抛 LLMException
    LLM_RETRY_MIN_SECONDS: float = 1.0         # 指数退避下限
    LLM_RETRY_MAX_SECONDS: float = 10.0        # 指数退避上限

    # ==================================================================== #
    # Embedding 调用参数
    # ==================================================================== #
    EMBEDDING_BATCH_SIZE: int = 10             # 单次批量向量化的文本条数上限
    EMBEDDING_TIMEOUT_SECONDS: float = 30.0
    EMBEDDING_MAX_RETRIES: int = 3
    EMBEDDING_RETRY_MIN_SECONDS: float = 1.0
    EMBEDDING_RETRY_MAX_SECONDS: float = 10.0

    # ==================================================================== #
    # RAG 配置
    # ==================================================================== #
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    RETRIEVE_TOP_K: int = 5

    # 余弦相似度下限（0~1），低于此分数的检索结果被过滤。
    # 该阈值与 VectorRetriever._distance_to_similarity 的换算方式绑定：
    # 入库与查询向量均 L2 归一化时，Chroma 返回平方欧氏距离 d，余弦 cos = 1 - d/2。
    # 旧实现用 1/(1+d)，值域恒在 [0.2, 1.0]，0.3 等价于要求 cos < -0.167，
    # 过滤永不触发；改为余弦语义后阈值才真正生效。
    # 请用真实语料标定：检索时日志会打印 scores 分布，
    # 取「明显无关片段的上四分位」作为该值。
    MIN_SIMILARITY_THRESHOLD: float = 0.5

    # Mock Embedding（无 Key 时的占位实现）专用阈值。
    # 它不是语义向量而是**词法重叠**向量，余弦量纲远低于真实 Embedding
    # （实测真实提问 0.18~0.46，无关查询 ≤0.05），沿用 0.5 会把所有结果
    # 过滤光、让无 Key 的演示看起来是坏的。该值由实测标定：
    # 0.1 下「相关片段全部保留、无关片段全部过滤」。
    MIN_SIMILARITY_THRESHOLD_MOCK: float = 0.1

    # 检索策略：
    #   similarity —— 纯向量相似度（与旧行为一致，默认）
    #   mmr        —— 最大边际相关性，牺牲少量相关性换取结果多样性，
    #                 缓解「top_k 里好几条取自同一段原文」的召回冗余
    RETRIEVAL_STRATEGY: Literal["similarity", "mmr"] = "similarity"
    RETRIEVAL_MMR_FETCH_K: int = 20            # MMR 候选池大小（需 > RETRIEVE_TOP_K）
    RETRIEVAL_MMR_LAMBDA: float = 0.5          # 0=最大多样性，1=最大相关性

    # 是否对召回结果按内容去重（同一段文本重复入库会产生完全相同的片段）
    ENABLE_CONTEXT_DEDUP: bool = True

    # 检索后重排：
    #   none —— 不重排（默认，零额外成本，行为与不引入重排时完全一致）
    #   llm  —— 用 LLM 对候选片段按相关性重排（多一次模型调用，换更准的排序）
    # 重排**只改顺序、不改分数**：阈值依然作用在向量相似度上，
    # 不会把 LLM 打分与余弦相似度混用同一个阈值。
    RERANK_STRATEGY: Literal["none", "llm"] = "none"
    # 重排候选池大小。必须 >= 最终 top_k，否则重排没有选择空间
    RERANK_CANDIDATES: int = 20
    # 重排 Prompt 中每个候选片段截取的字符数（控制 Prompt 规模与成本）
    RERANK_DOC_CHARS: int = 300

    # 注入 Prompt 的上下文总字符预算。
    # 这是「上下文溢出」的兜底闸门：top_k × chunk_size 可能远超模型窗口，
    # 超出预算的低分片段会被丢弃，而不是硬塞给 LLM。
    MAX_CONTEXT_CHARS: int = 6000

    # 对话历史的字符预算。历史是逐条原文注入的，条数上限（MAX_HISTORY_LENGTH）
    # 并不能约束长度：单条问题上限 2000 字符、答案可能数千字符，10 条足以
    # 撑爆窗口。这里按字符数从最近往前保留，超出的旧消息被丢弃。
    MAX_HISTORY_CHARS: int = 4000

    # ReAct scratchpad（Thought/Action/Observation 序列）字符预算。
    # 每步都会把完整 scratchpad 重新注入，若不设上限，第 n 步的 prompt
    # 约等于前 n-1 步之和，token 消耗随步数近似平方增长。
    MAX_SCRATCHPAD_CHARS: int = 8000

    # 单条工具观察结果（Observation）字符预算。
    # 检索工具一次可能返回 top_k 个 chunk（数千字符），不截断会迅速撑大 scratchpad。
    MAX_OBSERVATION_CHARS: int = 2000

    # ==================================================================== #
    # 对话配置
    # ==================================================================== #
    MAX_HISTORY_LENGTH: int = 10
    SESSION_EXPIRE_SECONDS: int = 3600

    # ==================================================================== #
    # Agent 配置
    # ==================================================================== #
    AGENT_MAX_STEPS: int = 5                   # ReAct 最大推理步数
    # 情节记忆压缩触发阈值（消息条数）。
    # 必须 > MAX_HISTORY_LENGTH，否则历史被截断到 10 条后立刻又超过阈值，
    # 导致每一轮都触发压缩，纯负收益。
    AGENT_COMPRESS_THRESHOLD: int = 20
    # 每次请求从数据库装载的历史消息上限。
    # 必须 > AGENT_COMPRESS_THRESHOLD，否则装载条数永远达不到压缩阈值，
    # 「情节记忆压缩」这条分支不可达，三层记忆会退化为两层。
    AGENT_HISTORY_LOAD_LIMIT: int = 60

    # ==================================================================== #
    # 安全配置
    # ==================================================================== #
    AUTH_ENABLED: bool = False                 # False 时免登录，便于本地开发与演示
    SECRET_KEY: str = "change-this-secret-key-in-production"
    ACCESS_TOKEN_EXPIRE_HOURS: int = 24
    JWT_ALGORITHM: str = "HS256"

    # ==================================================================== #
    # 校验
    # ==================================================================== #
    @field_validator("LLM_PROVIDER", "EMBEDDING_PROVIDER")
    @classmethod
    def _normalize_provider(cls, v: Optional[str]) -> Optional[str]:
        """供应商名统一小写去空格，空串视为未配置"""
        if v is None:
            return None
        return (v or "").strip().lower() or None

    @model_validator(mode="after")
    def _validate_rag_params(self) -> "Settings":
        """跨字段校验：把配置错误拦在启动期，而不是等到检索时才炸"""
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                f"CHUNK_OVERLAP({self.CHUNK_OVERLAP}) 必须小于 "
                f"CHUNK_SIZE({self.CHUNK_SIZE})，否则切分窗口无法前进"
            )
        if self.RETRIEVE_TOP_K < 1:
            raise ValueError("RETRIEVE_TOP_K 必须 >= 1")
        if not 0.0 <= self.MIN_SIMILARITY_THRESHOLD <= 1.0:
            raise ValueError("MIN_SIMILARITY_THRESHOLD 必须在 [0, 1] 区间内")
        if not 0.0 <= self.MIN_SIMILARITY_THRESHOLD_MOCK <= 1.0:
            raise ValueError("MIN_SIMILARITY_THRESHOLD_MOCK 必须在 [0, 1] 区间内")
        if (
            self.RETRIEVAL_STRATEGY == "mmr"
            and self.RETRIEVAL_MMR_FETCH_K <= self.RETRIEVE_TOP_K
        ):
            raise ValueError(
                f"MMR 模式下 RETRIEVAL_MMR_FETCH_K({self.RETRIEVAL_MMR_FETCH_K}) "
                f"必须大于 RETRIEVE_TOP_K({self.RETRIEVE_TOP_K})"
            )
        if self.LLM_MAX_RETRIES < 0 or self.EMBEDDING_MAX_RETRIES < 0:
            raise ValueError("重试次数不能为负数")
        for name in (
            "MAX_CONTEXT_CHARS",
            "MAX_HISTORY_CHARS",
            "MAX_SCRATCHPAD_CHARS",
            "MAX_OBSERVATION_CHARS",
            "RERANK_CANDIDATES",
            "RERANK_DOC_CHARS",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正数")
        if self.AGENT_HISTORY_LOAD_LIMIT <= self.AGENT_COMPRESS_THRESHOLD:
            raise ValueError(
                f"AGENT_HISTORY_LOAD_LIMIT({self.AGENT_HISTORY_LOAD_LIMIT}) "
                f"必须大于 AGENT_COMPRESS_THRESHOLD({self.AGENT_COMPRESS_THRESHOLD})，"
                f"否则装载的历史永远达不到压缩阈值，情节记忆压缩不会触发"
            )
        return self

    # ==================================================================== #
    # 派生信息
    # ==================================================================== #
    @property
    def resolved_embedding_provider(self) -> str:
        """Embedding 供应商：显式配置优先，否则跟随 LLM 供应商"""
        return (self.EMBEDDING_PROVIDER or self.LLM_PROVIDER or "zhipu").strip().lower()

    def get_provider_api_key(self, provider: str) -> Optional[str]:
        """按供应商名取 API Key"""
        return {
            "zhipu": self.ZHIPU_API_KEY,
            "qwen": self.DASHSCOPE_API_KEY,
        }.get((provider or "").strip().lower())

    def get_provider_base_url(self, provider: str) -> Optional[str]:
        """按供应商名取 OpenAI 兼容端点（允许用环境变量覆盖默认端点）"""
        return {
            "zhipu": self.ZHIPU_BASE_URL,
            "qwen": self.QWEN_BASE_URL,
        }.get((provider or "").strip().lower())

    def get_provider_model(self, provider: str) -> Optional[str]:
        """按供应商名取对话模型名"""
        return {
            "zhipu": self.ZHIPU_MODEL,
            "qwen": self.QWEN_MODEL,
        }.get((provider or "").strip().lower())

    def get_provider_embedding_model(self, provider: str) -> Optional[str]:
        """按供应商名取 Embedding 模型名"""
        return {
            "zhipu": self.ZHIPU_EMBEDDING_MODEL,
            "qwen": self.QWEN_EMBEDDING_MODEL,
        }.get((provider or "").strip().lower())

    # ==================================================================== #
    # 启动期安全自检
    # ==================================================================== #
    def assert_secure(self) -> None:
        """
        启动期安全自检（由 app.main 的 lifespan 调用）

        启用鉴权却沿用默认/过短的 SECRET_KEY 时，JWT 可被任意伪造，
        鉴权形同虚设。生产模式（DEBUG=False）直接拒绝启动；
        开发模式仅打印醒目告警，保留本地调试便利。
        """
        if not self.AUTH_ENABLED:
            return

        key = (self.SECRET_KEY or "").strip()
        if key.lower() in _INSECURE_SECRET_KEYS or len(key) < 16:
            message = (
                "AUTH_ENABLED=True 但 SECRET_KEY 仍为默认值或过短，"
                "JWT 可被伪造，请在 .env 中设置一个足够随机的 SECRET_KEY。"
            )
            if self.DEBUG:
                logger.warning("【安全告警】%s（当前 DEBUG=True，仅告警不阻断）", message)
            else:
                raise RuntimeError(message)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    获取配置单例。

    用 lru_cache 而非模块级变量：既保证进程内唯一，
    又让测试能通过 get_settings.cache_clear() 重新加载配置。
    """
    return Settings()


settings = get_settings()
