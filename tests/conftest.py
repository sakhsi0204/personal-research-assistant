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
