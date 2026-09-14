"""
Embedding 向量缓存（Cache Layer）
================================

设计原则：**失败开放（fail-open）**。

缓存只应该是加速器，不能成为故障源。Redis 没装、没起、网络抖动、序列化异常，
任何一种情况都必须静默降级为「未命中」，让请求照常走完整链路。

为此做了三件事：
1. **延迟连接** —— 构造时不建连，首次使用才探测，应用启动不依赖 Redis。
2. **短超时** —— 连接/读写各 0.5s，即使 Redis 卡死也不会拖垮接口。
   注意本机 6379 端口可能被非 Redis 服务占用（能握手但不懂 RESP），
   这时 read_response 会一直挂到超时，短超时是必须的。
3. **熔断** —— 连续失败 N 次后进入冷却期，冷却期内不再尝试，
   避免每个请求都白等一个超时；冷却结束后自动半开重试。

线程安全说明
------------
缓存会被 `asyncio.to_thread` 派发到线程池执行（Embedding 调用是同步 I/O），
因此这里的锁是 threading.Lock 而非 asyncio.Lock。
"""
from __future__ import annotations

import hashlib
import logging
import struct
import threading
import time
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

# bcrypt 无关的延迟导入：没装 redis 包也能正常跑（缓存自动关闭）
# 放在模块级 try 中，避免每次 get/set 都重复 import 查找
try:  # pragma: no cover - 取决于运行环境是否安装 redis
    import redis  # type: ignore

    _REDIS_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:  # pragma: no cover
    redis = None  # type: ignore[assignment]
    _REDIS_IMPORT_ERROR = exc


class EmbeddingCache:
    """
    Embedding 向量缓存

    存储格式：key -> struct.pack("<{n}f", *vector)，小端 float32，
    与机器字节序无关。1536 维向量约 6KB，比 JSON 文本小一个数量级。

    线程安全：内部用一把锁保护熔断状态和统计计数。
    Redis 客户端本身是连接池，线程安全。
    """

    KEY_PREFIX = "rag:emb:v2"

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        password: str | None = None,
        db: int | None = None,
        ttl: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.host = host or settings.REDIS_HOST
        self.port = port or settings.REDIS_PORT
        self.password = password or settings.REDIS_PASSWORD
        self.db = db if db is not None else settings.REDIS_DB
        self.ttl = ttl if ttl is not None else settings.REDIS_EMBEDDING_TTL
        self.enabled = (enabled if enabled is not None else settings.REDIS_ENABLED) and (
            redis is not None
        )

        if not self.enabled and _REDIS_IMPORT_ERROR is not None:
            logger.info(
                "未安装 redis 包，Embedding 缓存已关闭：%s", _REDIS_IMPORT_ERROR
            )

        self._client = None
        self._client_lock = threading.Lock()
        self._state_lock = threading.Lock()

        # 熔断状态
        self._consecutive_failures = 0
        self._disabled_until = 0.0              # 单调时间戳，在此之前不再尝试
        self._available: Optional[bool] = None  # None=未探测，True/False=已探测

        # 统计（供 /health 暴露，也是可观测性上的加分点）
        # hits / misses 只统计「真正访问过 Redis」的请求，
        # skipped 记录「压根没尝试」的请求（缓存关闭 / 熔断中）。
        # 这样 hit_rate 才是一个可信的分母，不会被降级流量冲淡。
        self._hits = 0
        self._misses = 0
        self._skipped = 0
        self._errors = 0

    # ------------------------------------------------------------------ #
    # 客户端 & 熔断
    # ------------------------------------------------------------------ #
    def _get_client(self):
        """获取 Redis 客户端，失败返回 None（延迟连接 + 熔断）"""
        if not self.enabled:
            return None

        now = time.monotonic()
        if now < self._disabled_until:
            return None  # 冷却期内不尝试

        if self._client is not None:
            return self._client

        # 建连失败要先退出 _client_lock 再记账：
        # _record_failure 内部会拿 _client_lock 去丢弃坏连接，
        # 若在这里调用会形成 锁A等锁B、锁B等锁A 的死锁。
        connect_error: Optional[BaseException] = None
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                client = redis.Redis(
                    host=self.host,
                    port=self.port,
                    password=self.password,
                    db=self.db,
                    socket_connect_timeout=settings.REDIS_CONNECT_TIMEOUT,
                    socket_timeout=settings.REDIS_SOCKET_TIMEOUT,
                    decode_responses=False,
                )
                client.ping()
                self._client = client
                logger.info("Redis 缓存已连接：%s:%s", self.host, self.port)
            except Exception as exc:  # noqa: BLE001 - 任何异常都要降级而非抛出
                connect_error = exc

        if connect_error is not None:
            self._record_failure(
                f"连接失败: {type(connect_error).__name__}: {connect_error}",
                discard_client=False,   # 连接根本没建成，无需丢弃
            )
            return None
        return self._client

    def _discard_client(self) -> None:
        """
        丢弃当前客户端，下次访问时重新建连并 ping 探活

        这是熔断能够自愈的关键：只置冷却时间而不丢连接的话，
        冷却结束后会继续复用那个已经失效的连接对象，
        每个请求都白等一次超时再熔断，永远回不到正常状态。
        """
        with self._client_lock:
            if self._client is None:
                return
            try:
                self._client.close()
            except Exception:  # noqa: BLE001 - 关闭失败无所谓，反正要丢弃了
                pass
            self._client = None

    def _record_failure(self, reason: str, discard_client: bool = True) -> None:
        """
        记录一次失败，达到阈值则熔断

        Args:
            reason: 失败原因，用于日志
            discard_client: 是否丢弃当前连接。默认丢弃，
                            只有「连接压根没建起来」的场景才传 False。
        """
        if discard_client:
            self._discard_client()

        with self._state_lock:
            self._errors += 1
            self._consecutive_failures += 1
            if self._consecutive_failures >= settings.REDIS_FAILURE_THRESHOLD:
                self._disabled_until = time.monotonic() + settings.REDIS_COOLDOWN_SECONDS
                if self._available is not False:
                    logger.warning(
                        "Redis 连续失败 %d 次，熔断 %ds（%s）",
                        self._consecutive_failures,
                        settings.REDIS_COOLDOWN_SECONDS,
                        reason,
                    )
                self._available = False
                self._consecutive_failures = 0

    def _record_success(self) -> None:
        """记录一次成功，重置熔断计数"""
        with self._state_lock:
            self._consecutive_failures = 0
            self._disabled_until = 0.0
            if self._available is not True:
                logger.info("Redis 缓存恢复可用")
            self._available = True

    # ------------------------------------------------------------------ #
    # 键
    # ------------------------------------------------------------------ #
    def _make_key(self, namespace: str, text: str) -> str:
        """缓存键 = 前缀 + 命名空间 + 文本 SHA256（避免长文本直接当键）"""
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{self.KEY_PREFIX}:{namespace}:{digest}"

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    @staticmethod
    def _encode(vector: list[float]) -> bytes:
        """向量 → 小端 float32 字节串"""
        return struct.pack(f"<{len(vector)}f", *vector)

    @staticmethod
    def _decode(blob: bytes) -> Optional[list[float]]:
        """字节串 → 向量；长度不是 4 的整数倍（数据损坏）时返回 None"""
        n = len(blob) // 4
        if n * 4 != len(blob):
            return None
        return list(struct.unpack(f"<{n}f", blob))

    # ------------------------------------------------------------------ #
    # 读写
    # ------------------------------------------------------------------ #
    def get(self, namespace: str, text: str) -> Optional[list[float]]:
        """读缓存，未命中或异常一律返回 None"""
        client = self._get_client()
        if client is None:
            # 缓存关闭或熔断中：压根没访问 Redis，记为 skipped 而非 miss，
            # 否则降级流量会把命中率分母冲大，让指标失真
            with self._state_lock:
                self._skipped += 1
            return None

        try:
            blob = client.get(self._make_key(namespace, text))
            if blob is None:
                with self._state_lock:
                    self._misses += 1
                return None
            vector = self._decode(blob)
            if vector is None:
                with self._state_lock:
                    self._misses += 1
                return None
            self._record_success()
            with self._state_lock:
                self._hits += 1
            return vector
        except Exception as exc:  # noqa: BLE001 - fail-open
            self._record_failure(f"读取失败: {type(exc).__name__}: {exc}")
            with self._state_lock:
                self._misses += 1
            return None

    def set(self, namespace: str, text: str, vector: list[float]) -> None:
        """写缓存，失败静默忽略"""
        client = self._get_client()
        if client is None:
            return  # 缓存不可用，直接放弃写入
        try:
            client.setex(
                self._make_key(namespace, text),
                self.ttl,
                self._encode(vector),
            )
            self._record_success()
        except Exception as exc:  # noqa: BLE001 - fail-open
            self._record_failure(f"写入失败: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def stats(self) -> dict:
        """返回缓存统计，供健康检查 / 监控使用"""
        with self._state_lock:
            hits, misses = self._hits, self._misses
            skipped, errors = self._skipped, self._errors
            available = self._available
            cooling = max(0.0, self._disabled_until - time.monotonic())

        total = hits + misses
        return {
            "enabled": self.enabled,
            "available": available,               # None=未探测 / True / False
            "circuit_open": cooling > 0,
            "circuit_recover_in_seconds": round(cooling, 1),
            "hits": hits,
            "misses": misses,
            "skipped": skipped,                   # 缓存关闭或熔断中，未访问 Redis
            "errors": errors,
            "hit_rate": round(hits / total, 4) if total else 0.0,
            "addr": f"{self.host}:{self.port}",
        }


_embedding_cache: Optional[EmbeddingCache] = None
_cache_lock = threading.Lock()


def get_embedding_cache() -> EmbeddingCache:
    """获取 Embedding 缓存单例（双重检查锁定，线程安全）"""
    global _embedding_cache
    if _embedding_cache is None:
        with _cache_lock:
            if _embedding_cache is None:
                _embedding_cache = EmbeddingCache()
    return _embedding_cache
