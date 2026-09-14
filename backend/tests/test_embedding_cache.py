"""
Embedding 缓存与归一化的单元测试

缓存的设计契约是 fail-open：Redis 没装、没起、网络抖动、序列化异常，
任何一种情况都必须退化成「当作没缓存」，绝不能让业务请求失败。

测试全部用 fakeredis 风格的替身对象注入 _client，不碰真实 Redis，
因此不需要任何外部服务就能跑。
"""
import math

import pytest
from langchain_core.embeddings import Embeddings

from app.ai.embeddings.cached_embedding import CachedNormalizedEmbeddings, l2_normalize
from app.core.cache import EmbeddingCache
from app.core.config import settings


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class FakeRedis:
    """最小可用的 Redis 替身，只实现缓存真正用到的 get / setex / ping / close"""

    def __init__(self, fail: bool = False):
        self.store = {}
        self.fail = fail
        self.closed = False
        self.get_calls = 0

    def _maybe_fail(self):
        if self.fail:
            raise ConnectionError("redis is down")

    def get(self, key):
        self.get_calls += 1
        self._maybe_fail()
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self._maybe_fail()
        self.store[key] = value

    def ping(self):
        self._maybe_fail()

    def close(self):
        self.closed = True


class FakeEmbeddings(Embeddings):
    """
    确定性的假 Embedding

    向量由文本内容推导：不同文本得到不同向量，同一文本永远得到同一个向量。
    这样才能断言「取回来的就是放进来的那条」，而不是碰巧相同。
    返回值刻意不归一化，用来验证装饰器确实做了归一化。
    """

    def __init__(self, dim: int = 8, scale: float = 5.0):
        self.dim = dim
        self.scale = scale
        self.calls = []          # 每次回源收到的 texts

    def _vector(self, text: str):
        seed = sum(ord(ch) for ch in text)
        return [((seed % (i + 3)) + 1.0) * self.scale for i in range(self.dim)]

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        self.calls.append([text])
        return self._vector(text)


@pytest.fixture
def cache():
    """一份独立缓存实例，默认不连真实 Redis"""
    return EmbeddingCache(enabled=True, ttl=60)


# --------------------------------------------------------------------------- #
# 缓存读写
# --------------------------------------------------------------------------- #
class TestCacheRoundTrip:
    def test_second_call_is_served_from_cache(self, cache):
        delegate = FakeEmbeddings()
        cache._client = FakeRedis()
        emb = CachedNormalizedEmbeddings(delegate, "zhipu:embedding-2", cache=cache)

        first = emb.embed_query("你好")
        second = emb.embed_query("你好")

        # 用 approx 而非精确相等：缓存以 float32 存储，读回时会有约 1e-9 的舍入误差。
        # 这个量级对余弦相似度毫无影响（远小于检索分数的有效区间）。
        # 真正证明「命中了缓存」的是下面这条：委托对象不再被调用。
        assert second == pytest.approx(first, abs=1e-6)
        assert delegate.calls == [["你好"]], "第二次应命中缓存，不再回源"
        assert cache.stats()["hits"] == 1
        assert cache.stats()["misses"] == 1

    def test_different_namespaces_never_share_entries(self, cache):
        """
        不同 embedding 模型的向量空间不同。

        若命名空间不带 model，切换模型后会静默读到旧模型产出的向量，
        检索结果完全错误却不会有任何报错——这是缓存最危险的失效模式。
        """
        cache._client = FakeRedis()
        zhipu = CachedNormalizedEmbeddings(FakeEmbeddings(scale=2.0), "zhipu:embedding-2", cache=cache)
        qwen = CachedNormalizedEmbeddings(FakeEmbeddings(scale=9.0), "qwen:text-embedding-v2", cache=cache)

        zhipu.embed_query("同一个问题")
        qwen.embed_query("同一个问题")

        assert cache.stats()["hits"] == 0, "跨模型绝不应当命中"

    def test_stored_vector_survives_float32_round_trip(self, cache):
        """缓存以 float32 存储，读回后仍需与原始数据高度接近"""
        delegate = FakeEmbeddings()
        cache._client = FakeRedis()
        emb = CachedNormalizedEmbeddings(delegate, "ns", cache=cache)

        direct = emb.embed_query("精度检查")
        cached = emb.embed_query("精度检查")

        assert cached == pytest.approx(direct, abs=1e-6)


# --------------------------------------------------------------------------- #
# 归一化
# --------------------------------------------------------------------------- #
class TestNormalization:
    def test_embed_documents_normalizes_every_vector(self, cache):
        cache._client = FakeRedis()
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)

        out = emb.embed_documents(["第一段", "第二段", "第三段"])

        assert len(out) == 3
        for v in out:
            assert math.sqrt(sum(x * x for x in v)) == pytest.approx(1.0)

    def test_embed_query_normalizes(self, cache):
        cache._client = FakeRedis()
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)

        v = emb.embed_query("查询文本")

        assert math.sqrt(sum(x * x for x in v)) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# 批量回源的顺序保证
# --------------------------------------------------------------------------- #
class TestBatchOrdering:
    def test_partial_hits_are_placed_back_at_original_positions(self, cache):
        """
        部分命中的场景：只有未命中的文本会回源，
        结果必须按原始下标回填，不能按回源顺序追加。
        """
        cache._client = FakeRedis()
        delegate = FakeEmbeddings()
        emb = CachedNormalizedEmbeddings(delegate, "ns", cache=cache)

        emb.embed_query("a")          # 只把 "a" 放进缓存
        delegate.calls.clear()

        out = emb.embed_documents(["a", "b", "c"])

        assert delegate.calls == [["b", "c"]], "只回源未命中的部分"
        assert out[0] == pytest.approx(l2_normalize(delegate._vector("a")))
        assert out[1] == pytest.approx(l2_normalize(delegate._vector("b")))
        assert out[2] == pytest.approx(l2_normalize(delegate._vector("c")))

    def test_result_order_follows_input_not_cache_state(self, cache):
        cache._client = FakeRedis()
        delegate = FakeEmbeddings()
        emb = CachedNormalizedEmbeddings(delegate, "ns", cache=cache)

        emb.embed_documents(["x", "y", "z"])
        delegate.calls.clear()

        out = emb.embed_documents(["z", "x", "y"])   # 换个顺序再取

        assert delegate.calls == []                   # 全部命中，未回源
        assert out[0] == pytest.approx(l2_normalize(delegate._vector("z")))
        assert out[1] == pytest.approx(l2_normalize(delegate._vector("x")))
        assert out[2] == pytest.approx(l2_normalize(delegate._vector("y")))

    def test_empty_batch_short_circuits(self, cache):
        cache._client = FakeRedis()
        delegate = FakeEmbeddings()
        emb = CachedNormalizedEmbeddings(delegate, "ns", cache=cache)

        assert emb.embed_documents([]) == []
        assert delegate.calls == []

    def test_duplicate_texts_in_one_batch(self, cache):
        cache._client = FakeRedis()
        delegate = FakeEmbeddings()
        emb = CachedNormalizedEmbeddings(delegate, "ns", cache=cache)

        out = emb.embed_documents(["dup", "other", "dup"])

        assert out[0] == pytest.approx(out[2])
        assert out[0] != pytest.approx(out[1])


# --------------------------------------------------------------------------- #
# fail-open：缓存故障绝不能拖垮业务
# --------------------------------------------------------------------------- #
class TestFailOpen:
    def test_redis_error_still_returns_vector(self, cache):
        cache._client = FakeRedis(fail=True)
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)

        out = emb.embed_query("Redis 挂了也要能回答")

        assert out, "缓存故障时必须回源拿到向量"
        assert math.sqrt(sum(x * x for x in out)) == pytest.approx(1.0)
        assert cache.stats()["errors"] >= 1

    def test_disabled_cache_never_touches_redis(self, cache):
        cache.enabled = False
        fake = FakeRedis()
        cache._client = fake
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)

        emb.embed_query("关闭缓存")

        assert fake.get_calls == 0
        assert cache.stats()["skipped"] >= 1

    def test_write_failure_is_silent(self, cache):
        """写缓存失败不应该抛异常——数据已经算出来了，没必要为此失败"""
        cache._client = FakeRedis(fail=True)
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)

        emb.embed_documents(["写失败也要返回"])   # 不抛异常即为通过


# --------------------------------------------------------------------------- #
# 熔断与自愈
# --------------------------------------------------------------------------- #
class TestCircuitBreaker:
    def test_opens_after_threshold_and_discards_stale_client(self, cache, monkeypatch):
        """
        熔断的关键不只是「暂停访问」，还要丢掉那个坏连接。

        只置冷却时间而不丢连接的话，冷却结束后会继续复用失效的客户端对象，
        每个请求都白等一次超时再熔断，永远回不到正常状态。
        """
        monkeypatch.setattr(settings, "REDIS_FAILURE_THRESHOLD", 2)
        monkeypatch.setattr(settings, "REDIS_COOLDOWN_SECONDS", 60)

        fake = FakeRedis(fail=True)
        cache._client = fake
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)

        emb.embed_query("第 1 次失败")
        emb.embed_query("第 2 次失败，达到阈值")

        assert cache.stats()["circuit_open"] is True
        assert cache._client is None, "坏连接必须被丢弃，否则无法自愈"
        assert fake.closed is True

    def test_requests_are_skipped_while_circuit_is_open(self, cache, monkeypatch):
        """熔断期间不应再访问 Redis，直接记为 skipped"""
        monkeypatch.setattr(settings, "REDIS_FAILURE_THRESHOLD", 1)
        monkeypatch.setattr(settings, "REDIS_COOLDOWN_SECONDS", 60)

        cache._client = FakeRedis(fail=True)
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)

        emb.embed_query("触发熔断")
        skipped_before = cache.stats()["skipped"]
        emb.embed_query("熔断中的请求")

        assert cache.stats()["skipped"] > skipped_before

    def test_recovers_after_cooldown(self, cache, monkeypatch):
        """冷却结束后半开重试，Redis 恢复可用则回到正常状态"""
        monkeypatch.setattr(settings, "REDIS_FAILURE_THRESHOLD", 1)
        monkeypatch.setattr(settings, "REDIS_COOLDOWN_SECONDS", 0)

        cache._client = FakeRedis(fail=True)
        emb = CachedNormalizedEmbeddings(FakeEmbeddings(), "ns", cache=cache)
        emb.embed_query("触发熔断")

        good = FakeRedis()
        cache._client = good
        emb.embed_query("熔断结束后重试")

        assert cache.stats()["circuit_open"] is False
        assert good.get_calls >= 1, "冷却结束后应当重新访问 Redis"
