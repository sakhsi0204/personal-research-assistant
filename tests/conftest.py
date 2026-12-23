"""Shared fixtures: a temporary data folder, a small generated PDF and a fake arXiv client."""

from datetime import datetime, timezone

import arxiv
import pymupdf
import pytest

from app import config, database

SAMPLE_PAGES = [
    "Transformers use self attention to model sequences.",
    "Dropout is applied to the output of each sub layer.",
    "The model reaches a BLEU score of 28.4 on English to German.",
]


@pytest.fixture
def tmp_data_dir(tmp_path, monkeypatch):
    """Point every data path at a fresh temporary folder."""
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "PDF_DIR", data_dir / "pdfs")
    monkeypatch.setattr(config, "TEXT_DIR", data_dir / "text")
    monkeypatch.setattr(config, "INDEX_DIR", data_dir / "indexes")
    monkeypatch.setattr(config, "DB_PATH", data_dir / "test.db")
    monkeypatch.setattr(database, "DB_NAME", data_dir / "test.db")
    return data_dir


@pytest.fixture
def sample_pdf(tmp_path):
    """A 3-page PDF with known text on each page."""
    path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    for text in SAMPLE_PAGES:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


# ---------- fake arXiv client (no network) ----------

def make_result(short_id="1706.03762v7", title="Attention Is All You\n  Need",
                authors=("Ashish Vaswani", "Noam Shazeer"), pdf_href=None,
                summary="The dominant sequence\ntransduction models.",
                published=datetime(2017, 6, 12, 17, 57, tzinfo=timezone.utc),
                category="cs.CL"):
    """Build an arxiv.Result like the real API returns."""
    links = []
    if pdf_href is not None:
        links.append(arxiv.Result.Link(pdf_href, title="pdf", rel="related",
                                       content_type="application/pdf"))
    return arxiv.Result(
        entry_id=f"http://arxiv.org/abs/{short_id}",
        published=published,
        title=title,
        authors=[arxiv.Result.Author(name) for name in authors],
        summary=summary,
        primary_category=category,
        links=links,
    )


class FakeClient:
    """Stands in for arxiv.Client: returns canned results, records searches."""

    def __init__(self, results_by_id=None, search_results=None, results_by_query=None):
        self.results_by_id = results_by_id or {}
        self.search_results = search_results or []
        self.results_by_query = results_by_query  # if set, only these queries match
        self.searches = []

    def results(self, search):
        self.searches.append(search)
        if search.id_list:
            return iter([self.results_by_id[i] for i in search.id_list
                         if i in self.results_by_id])
        if self.results_by_query is not None:
            return iter(self.results_by_query.get(search.query, [])[: search.max_results])
        return iter(self.search_results[: search.max_results])


@pytest.fixture
def fake_client():
    return FakeClient()


class _NoNetworkClient:
    def results(self, search):
        raise AssertionError("a test tried to call the real arXiv API")


@pytest.fixture(autouse=True)
def no_real_arxiv(monkeypatch):
    """Every test starts with arXiv access blocked; tests opt in to a FakeClient."""
    from app import arxiv_client
    monkeypatch.setattr(arxiv_client, "_client", _NoNetworkClient())


# ---------- fake embedding model (fast, deterministic, no download) ----------

import re as _re
import zlib

import numpy as np


class FakeEmbedder:
    """Stands in for embeddings.Embedder.

    Vectors are bag-of-words hashes, so texts sharing words are similar.
    Every word counts as one token.
    """

    model_name = "fake-model"
    dimension = 64
    max_tokens = 254

    def __init__(self):
        self.encoded = []   # every batch of texts passed to encode()

    query_prefix = ""

    def count_tokens(self, word):
        return 1

    def count_text_tokens(self, text):
        return sum(self.count_tokens(word) for word in text.split())

    def encode_query(self, query):
        return self.encode([self.query_prefix + query])[0]

    def encode(self, texts, batch_size=32):
        texts = list(texts)
        self.encoded.append(texts)
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in _re.findall(r"[a-z0-9]+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    """Every test uses the fake model; tests marked `real_model` opt out."""
    from app import embeddings, vector_index
    monkeypatch.setattr(vector_index, "_indexes", {})
    embedder = FakeEmbedder()
    monkeypatch.setattr(embeddings, "_embedder", embedder)
    return embedder


# ---------- fake reranker (fast, deterministic, no download) ----------

class FakeReranker:
    """Stands in for reranker.Reranker: score = distinct question words in the text."""

    max_tokens = 512

    def __init__(self, model_name):
        self.model_name = model_name
        self.calls = []     # (question, texts) for every score() call

    @property
    def max_chunk_tokens(self):
        from app import config
        return self.max_tokens - 3 - config.RERANK_QUERY_TOKENS

    def count_tokens(self, word):
        return 1

    def trim_query(self, query):
        from app import config
        return " ".join(query.split()[:config.RERANK_QUERY_TOKENS])

    def score(self, query, texts):
        texts = list(texts)
        self.calls.append((query, texts))
        words = set(_re.findall(r"[a-z0-9]+", query.lower()))
        return np.array([len(words & set(_re.findall(r"[a-z0-9]+", t.lower()))) for t in texts],
                        dtype=np.float32)


@pytest.fixture(autouse=True)
def fake_reranker(monkeypatch):
    """Every test uses the fake reranker instead of downloading the real one."""
    from app import config, reranker
    fake = FakeReranker(config.RERANKER_MODEL)
    monkeypatch.setattr(reranker, "_reranker", fake)
    return fake


@pytest.fixture
def no_reranker(monkeypatch):
    """Turn reranking off (RERANKER_MODEL empty)."""
    from app import config
    monkeypatch.setattr(config, "RERANKER_MODEL", "")


@pytest.fixture(autouse=True)
def no_real_gemini(monkeypatch):
    """No test can call the real Gemini API: the key is blanked for every test."""
    from app import config, llm
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config, "GEMINI_MODEL", "test-model")
    monkeypatch.setattr(llm, "_llm", None)
