"""
检索数值链路单元测试：L2 归一化 + 距离到余弦的换算

这两段代码决定了「相似度」这个数字到底是什么意思：
  - l2_normalize 保证入库与查询的向量都是单位向量
  - _distance_to_similarity 把 Chroma 的平方欧氏距离换算成余弦

代码都很短，但一旦算错，整个过滤逻辑会以「看起来能跑」的方式静默失效：
阈值还在比较，只是比较的对象已经不是相似度了——配置里的
MIN_SIMILARITY_THRESHOLD 会变成一个没有物理含义的魔数。

所以这里的用例刻意覆盖边界（零向量、NaN、越界距离），而不只是 happy path。
"""
import math

import pytest

from app.ai.embeddings.cached_embedding import l2_normalize
from app.ai.retrievers.vector_retriever import VectorRetriever


class TestL2Normalize:
    """L2 归一化"""

    def test_already_unit_vector_unchanged(self):
        assert l2_normalize([1.0, 0.0, 0.0]) == pytest.approx([1.0, 0.0, 0.0])

    def test_scales_to_unit_length(self):
        out = l2_normalize([3.0, 4.0])
        assert math.sqrt(sum(x * x for x in out)) == pytest.approx(1.0)

    def test_zero_vector_returned_as_is(self):
        """零向量必须原样返回，否则除零会产生 NaN 并污染整个索引"""
        v = [0.0, 0.0, 0.0]
        assert l2_normalize(v) == v

    def test_nan_returned_as_is(self):
        """NaN 无法与自身比较，用 norm != norm 识别并原样放行"""
        out = l2_normalize([float("nan"), 1.0])
        assert math.isnan(out[0])

    def test_direction_preserved_with_negative_components(self):
        assert l2_normalize([-3.0, -4.0]) == pytest.approx([-0.6, -0.8])

    def test_small_magnitude_vector(self):
        """极小模长的向量同样要归一化，不能因浮点下溢退化成零向量"""
        out = l2_normalize([1e-8, 1e-8])
        assert math.sqrt(sum(x * x for x in out)) == pytest.approx(1.0)

    def test_does_not_mutate_input(self):
        v = [3.0, 4.0]
        l2_normalize(v)
        assert v == [3.0, 4.0]


class TestDistanceToSimilarity:
    """Chroma 距离 → 余弦相似度

    前置条件（由 CachedNormalizedEmbeddings 保证）：入库与查询向量均已 L2 归一化，
    此时平方欧氏距离 d 与余弦 cos 满足 d = 2 - 2·cos。
    """

    @pytest.mark.parametrize(
        "distance,expected",
        [
            (0.0, 1.0),   # 完全相同
            (0.4, 0.8),   # cos = 0.8，典型相关片段
            (1.0, 0.5),   # cos = 0.5
            (2.0, 0.0),   # 正交
            (4.0, 0.0),   # 完全相反，截断到 0
        ],
    )
    def test_known_mappings(self, distance, expected):
        assert VectorRetriever._distance_to_similarity(distance) == pytest.approx(expected)

    def test_round_trip_with_cosine(self):
        """核心恒等式：cos 转成距离再换回来必须还原"""
        for cos in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
            distance = 2 - 2 * cos
            assert VectorRetriever._distance_to_similarity(distance) == pytest.approx(cos)

    def test_clamped_into_unit_interval(self):
        """浮点误差或未归一化数据造成的越界距离，必须夹回 [0, 1]"""
        assert VectorRetriever._distance_to_similarity(-0.5) == 1.0
        assert VectorRetriever._distance_to_similarity(99.0) == 0.0

    def test_monotonically_decreasing(self):
        """距离越大相似度越低，不能出现非单调的换算"""
        values = [
            VectorRetriever._distance_to_similarity(d / 10.0)
            for d in range(0, 41)
        ]
        assert all(a >= b for a, b in zip(values, values[1:]))

    def test_threshold_is_now_meaningful(self):
        """
        回归测试：旧实现用 1/(1+d)，归一化向量下值域恒在 [0.2, 1.0]，
        无关内容也能拿到 0.25+，阈值过滤形同虚设。

        换成余弦语义后，不相关片段（cos ≈ 0.3）必须落在默认阈值之下。
        """
        irrelevant_distance = 2 - 2 * 0.3      # cos = 0.3 的不相关内容
        relevant_distance = 2 - 2 * 0.8        # cos = 0.8 的高度相关内容

        irrelevant = VectorRetriever._distance_to_similarity(irrelevant_distance)
        relevant = VectorRetriever._distance_to_similarity(relevant_distance)

        assert irrelevant == pytest.approx(0.3)
        assert relevant == pytest.approx(0.8)
        assert irrelevant < 0.5 <= relevant    # 0.5 是 MIN_SIMILARITY_THRESHOLD 默认值
