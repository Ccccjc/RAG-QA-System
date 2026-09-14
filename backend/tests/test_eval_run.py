"""评估 CLI 的凭据预检测试

只覆盖 `--preflight` 这一个入口，全部用替身，不发任何真实请求。

为什么值得单测
--------------
预检的价值全在「失败时说清楚是什么问题」。这类逻辑最容易在改动中被
悄悄写坏——比如把异常吞掉、或者失败却返回 0，结果预检「通过」了但
完整评估照样崩。所以这里把「返回值语义」和「提示文案」都锁住。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from evals import run_eval  # noqa: E402


# --------------------------------------------------------------------------- #
# 替身
# --------------------------------------------------------------------------- #
class FakeEmbedding:
    """按需成功或抛错的最小 Embedding 替身"""

    def __init__(self, is_mock: bool = False, error: Exception | None = None, dim: int = 1536):
        self.is_mock = is_mock
        self._error = error
        self._dim = dim
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        if self._error is not None:
            raise self._error
        return [0.1] * self._dim


class FakeLLM:
    """记录调用次数的最小 LLM 替身"""

    def __init__(self, use_mock: bool = False, error: Exception | None = None):
        self.use_mock = use_mock
        self._error = error
        self.calls: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self._error is not None:
            raise self._error
        return "可用"


@pytest.fixture
def patch_clients(monkeypatch):
    """把 run_eval 里的两个工厂替换成替身，返回可改属性的容器"""

    def _install(embedding: FakeEmbedding, llm: FakeLLM) -> None:
        monkeypatch.setattr(run_eval, "get_embedding", lambda: embedding, raising=True)
        monkeypatch.setattr(run_eval, "get_llm", lambda: llm, raising=True)

    return _install


# --------------------------------------------------------------------------- #
# 预检
# --------------------------------------------------------------------------- #
class TestPreflight:
    def test_all_good_returns_zero_and_probes_both(self, patch_clients, capsys):
        embedding, llm = FakeEmbedding(), FakeLLM()
        patch_clients(embedding, llm)

        code = run_eval.preflight(include_llm=True)

        assert code == 0
        assert embedding.calls == ["预检"]
        assert len(llm.calls) == 1
        out = capsys.readouterr().out
        assert "Embedding 调用成功（维度 1536）" in out
        assert "LLM 调用成功" in out

    def test_embedding_failure_returns_nonzero_and_hints_cause(self, patch_clients, capsys):
        """欠费/鉴权失败必须是非零退出，否则 CI 里会把坏 Key 当成通过"""
        error = RuntimeError("Error code: 400 - {'type': 'Arrearage'}")
        patch_clients(FakeEmbedding(error=error), FakeLLM())

        code = run_eval.preflight(include_llm=True)

        assert code == 1
        out = capsys.readouterr().out
        assert "Embedding 调用失败" in out
        assert "Arrearage" in out, "要把 SDK 的真实原因透出来"
        assert "账户欠费" in out, "要给出可执行的排查方向"

    def test_llm_failure_returns_nonzero(self, patch_clients, capsys):
        patch_clients(FakeEmbedding(), FakeLLM(error=RuntimeError("connection reset")))

        code = run_eval.preflight(include_llm=True)

        assert code == 1
        assert "LLM 调用失败" in capsys.readouterr().out

    def test_llm_not_probed_without_rerank(self, patch_clients, capsys):
        """没开重排就不该为一次探测白花模型调用"""
        embedding, llm = FakeEmbedding(), FakeLLM()
        patch_clients(embedding, llm)

        code = run_eval.preflight(include_llm=False)

        assert code == 0
        assert llm.calls == []
        assert "跳过 LLM 探测" in capsys.readouterr().out

    def test_mock_mode_skips_network_probe(self, patch_clients, capsys):
        """Mock 模式下没有可预检的外部调用，不应发请求，也不应判失败"""
        embedding, llm = FakeEmbedding(is_mock=True), FakeLLM(use_mock=True)
        patch_clients(embedding, llm)

        code = run_eval.preflight(include_llm=True)

        assert code == 0
        assert embedding.calls == []
        assert llm.calls == []
        out = capsys.readouterr().out
        assert out.count("Mock 模式") == 2


class TestBrief:
    @pytest.mark.parametrize(
        "exc,expected_start",
        [
            (ValueError("boom"), "ValueError: boom"),
            (RuntimeError(""), "RuntimeError"),
            (RuntimeError("a\n  b\tc"), "RuntimeError: a b c"),
        ],
    )
    def test_collapses_to_one_line(self, exc, expected_start):
        assert run_eval._brief(exc) == expected_start

    def test_truncates_long_messages(self):
        result = run_eval._brief(RuntimeError("x" * 500), limit=50)

        assert result.endswith("…")
        assert len(result) < 90


class TestArgParsing:
    def test_preflight_flag_defaults_off(self):
        assert run_eval.parse_args([]).preflight is False

    def test_preflight_flag_parses(self):
        assert run_eval.parse_args(["--preflight"]).preflight is True

    def test_preflight_takes_effect_before_reading_corpus(self, monkeypatch, capsys):
        """--preflight 必须在读语料/建索引之前返回，否则预检就没意义了"""
        monkeypatch.setattr(run_eval, "get_embedding", lambda: FakeEmbedding())
        monkeypatch.setattr(run_eval, "get_llm", lambda: FakeLLM())

        def _explode(*args, **kwargs):  # pragma: no cover - 被调用即为失败
            raise AssertionError("--preflight 不应该走到语料加载")

        monkeypatch.setattr(run_eval.harness, "load_corpus_documents", _explode)

        assert run_eval.main(["--preflight"]) == 0
        assert "凭据预检" in capsys.readouterr().out
