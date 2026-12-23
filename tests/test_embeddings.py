import numpy as np
import pytest

from app import config, embeddings
from app.chunker import chunk_pages
from app.document_handler import extract_text
from app.embeddings import Embedder, get_embedder


def _model_is_downloaded():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    name = config.EMBEDDING_MODEL
    repo_id = name if "/" in name else f"sentence-transformers/{name}"
    path = try_to_load_from_cache(repo_id, "config.json")
    return isinstance(path, str)


needs_model = pytest.mark.skipif(not _model_is_downloaded(), reason="embedding model not downloaded")


@pytest.fixture(scope="module")
def real_embedder():
    return Embedder()


# ---------- without loading the model ----------

def test_creating_an_embedder_does_not_load_the_model():
    embedder = Embedder("some-model")
    assert embedder.model_name == "some-model"
    assert embedder._model is None


def test_default_model_comes_from_config():
    assert Embedder().model_name == config.EMBEDDING_MODEL


def test_get_embedder_returns_one_shared_instance(monkeypatch):
    monkeypatch.setattr(embeddings, "_embedder", None)
    first = get_embedder()
    assert isinstance(first, Embedder)
    assert get_embedder() is first
    assert first._model is None  # still not loaded


def test_count_tokens_is_cached():
    class CountingTokenizer:
        calls = 0

        def tokenize(self, word):
            CountingTokenizer.calls += 1
            return list(word)

    class Model:
        tokenizer = CountingTokenizer()

    embedder = Embedder("x")
    embedder._model = Model()
    assert embedder.count_tokens("abc") == 3
    assert embedder.count_tokens("abc") == 3
    assert CountingTokenizer.calls == 1


# ---------- with the real model ----------

@pytest.mark.real_model
@needs_model
def test_real_model_shape_and_limits(real_embedder):
    # bge-small-en-v1.5: 384-number vectors, reads 512 tokens (510 of text + 2 special)
    assert real_embedder.dimension == 384
    assert real_embedder.max_tokens == 510


@pytest.mark.real_model
@needs_model
def test_real_vectors_are_unit_length_float32(real_embedder):
    vectors = real_embedder.encode(["first text", "second text"])
    assert vectors.dtype == np.float32
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


@pytest.mark.real_model
@needs_model
def test_real_encode_empty_list(real_embedder):
    assert real_embedder.encode([]).shape == (0, 384)


@pytest.mark.real_model
@needs_model
def test_real_similar_meaning_scores_higher(real_embedder):
    query = real_embedder.encode_query("Why are attention scores scaled?")
    related, unrelated = real_embedder.encode([
        "Scaled dot-product attention divides by the square root of the key dimension.",
        "The cat sat on the mat.",
    ])
    assert query @ related > query @ unrelated + 0.15


@pytest.mark.real_model
@needs_model
def test_real_token_counts(real_embedder):
    assert real_embedder.count_tokens("the") == 1
    assert real_embedder.count_tokens("transformers") >= 1
    assert real_embedder.count_tokens("Salakhutdinov") > 1


REAL_PDF = config.PDF_DIR / "1706.03762.pdf"   # Attention Is All You Need, once added to the library


@pytest.mark.real_model
@pytest.mark.real_pdf
@needs_model
@pytest.mark.skipif(not REAL_PDF.exists(), reason="real paper not downloaded")
def test_real_chunks_fit_the_model(real_embedder):
    """Counting tokens word by word must match the tokenizer on the whole text,
    so full-size chunks never exceed what the model reads."""
    chunks = chunk_pages(extract_text(REAL_PDF), chunk_size=real_embedder.max_tokens,
                         overlap=100, count_tokens=real_embedder.count_tokens)
    tokenizer = real_embedder.model.tokenizer
    for chunk in chunks:
        whole = len(tokenizer(chunk.text)["input_ids"])          # includes 2 special tokens
        assert whole == real_embedder.count_text_tokens(chunk.text) + 2
        assert whole <= real_embedder.model.max_seq_length


# ---------- query prefixes ----------

def test_bge_models_get_their_recommended_query_prefix(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_QUERY_PREFIX", None)
    assert Embedder("BAAI/bge-small-en-v1.5").query_prefix.startswith("Represent this sentence")


def test_unknown_models_get_no_prefix(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_QUERY_PREFIX", None)
    assert Embedder("some/other-model").query_prefix == ""


def test_prefix_setting_overrides_the_default(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_QUERY_PREFIX", "")
    assert Embedder("BAAI/bge-small-en-v1.5").query_prefix == ""
    assert Embedder("BAAI/bge-small-en-v1.5", query_prefix="q: ").query_prefix == "q: "


def test_encode_query_adds_prefix_but_encode_does_not():
    seen = []

    class Model:
        def encode(self, texts, **kwargs):
            seen.extend(texts)
            return np.zeros((len(texts), 3), dtype=np.float32)

    embedder = Embedder("x", query_prefix="query: ")
    embedder._model = Model()
    embedder.encode_query("hello")
    embedder.encode(["a chunk"])
    assert seen == ["query: hello", "a chunk"]


# ---- load_model: cache first, online only if missing ----------------------------

def test_load_model_uses_the_local_cache_without_network():
    from app.embeddings import load_model
    calls = []

    class Model:
        def __init__(self, name, **kwargs):
            calls.append(kwargs)

    load_model(Model, "some/model")
    assert calls == [{"local_files_only": True}]


def test_load_model_downloads_when_not_cached():
    from app.embeddings import load_model
    calls = []

    class Model:
        def __init__(self, name, **kwargs):
            calls.append(kwargs)
            if kwargs.get("local_files_only"):
                raise OSError("not in cache")

    load_model(Model, "some/model")
    assert calls == [{"local_files_only": True}, {}]
