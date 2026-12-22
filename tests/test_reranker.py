import numpy as np
import pytest

from app import config, reranker
from app.reranker import Reranker, get_reranker


def _model_is_downloaded():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(config.RERANKER_MODEL, "config.json"), str)


needs_model = pytest.mark.skipif(not _model_is_downloaded(), reason="reranker model not downloaded")


class FakeTokenizer:
    def tokenize(self, word):
        return [word[i:i + 3] for i in range(0, len(word), 3)]   # 1 token per 3 letters


class FakeCrossEncoder:
    max_length = 512
    tokenizer = FakeTokenizer()

    def __init__(self):
        self.pairs = []

    def predict(self, pairs, **kwargs):
        self.pairs.extend(pairs)
        return [float(len(text)) for _, text in pairs]


def reranker_with_fake_model():
    r = Reranker("fake")
    r._model = FakeCrossEncoder()
    return r


def test_creating_does_not_load_the_model():
    assert Reranker("x")._model is None


def test_room_left_for_chunks(monkeypatch):
    monkeypatch.setattr(config, "RERANK_QUERY_TOKENS", 64)
    assert reranker_with_fake_model().max_chunk_tokens == 512 - 3 - 64


def test_trim_query_keeps_whole_words_within_budget(monkeypatch):
    monkeypatch.setattr(config, "RERANK_QUERY_TOKENS", 4)
    r = reranker_with_fake_model()
    # "abcdef" = 2 tokens, "abc" = 1, "abcdefg" = 3 -> stop before it
    assert r.trim_query("abcdef abc abcdefg abc") == "abcdef abc"


def test_short_query_is_unchanged():
    assert reranker_with_fake_model().trim_query("why scale dot products") == "why scale dot products"


def test_score_pairs_question_with_each_text(monkeypatch):
    r = reranker_with_fake_model()
    scores = r.score("question", ["a", "bbb"])
    assert scores.dtype == np.float32
    assert scores.tolist() == [1.0, 3.0]
    assert r._model.pairs == [("question", "a"), ("question", "bbb")]


def test_score_no_texts():
    assert reranker_with_fake_model().score("q", []).shape == (0,)


def test_get_reranker_off_when_model_setting_empty(monkeypatch):
    monkeypatch.setattr(config, "RERANKER_MODEL", "")
    assert get_reranker() is None


def test_get_reranker_follows_the_setting(monkeypatch):
    monkeypatch.setattr(reranker, "_reranker", None)
    monkeypatch.setattr(config, "RERANKER_MODEL", "model-a")
    first = get_reranker()
    assert get_reranker() is first and first.model_name == "model-a"
    monkeypatch.setattr(config, "RERANKER_MODEL", "model-b")
    assert get_reranker().model_name == "model-b"


@pytest.fixture(scope="module")
def real_reranker():
    return Reranker()


@pytest.mark.real_model
@needs_model
def test_real_reranker_limits(real_reranker):
    assert real_reranker.max_tokens == 512


@pytest.mark.real_model
@needs_model
def test_real_reranker_prefers_the_answer(real_reranker):
    good, bad = real_reranker.score("what dropout rate was used", [
        "For the base model, we use a rate of Pdrop = 0.1 for dropout.",
        "The encoder is composed of a stack of N = 6 identical layers.",
    ])
    assert good > bad


@pytest.mark.real_model
@needs_model
def test_real_reranker_and_embedder_count_tokens_alike(real_reranker):
    from app.embeddings import Embedder
    embedder = Embedder()
    for word in ["attention", "Salakhutdinov", "warmup_steps", "√dk", "Pdrop"]:
        assert real_reranker.count_tokens(word) == embedder.count_tokens(word)
