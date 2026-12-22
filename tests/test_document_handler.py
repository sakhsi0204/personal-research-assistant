import urllib.error
import urllib.request

import pytest

from app import config
from app.document_handler import download_pdf, extract_text, get_pdf_stats, save_text
from tests.conftest import SAMPLE_PAGES


# ---------- extract_text ----------

def test_extract_text_returns_one_entry_per_page(sample_pdf):
    pages = extract_text(sample_pdf)
    assert list(pages.keys()) == [1, 2, 3]


def test_extract_text_keeps_page_order_and_content(sample_pdf):
    pages = extract_text(sample_pdf)
    for page_num, expected in enumerate(SAMPLE_PAGES, start=1):
        assert expected in pages[page_num]


def test_extract_text_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_text(tmp_path / "does_not_exist.pdf")


# ---------- get_pdf_stats ----------

def test_get_pdf_stats_counts_pages_and_words():
    stats = get_pdf_stats({1: "one two three", 2: "four five"})
    assert stats == {"pages": 2, "words": 5}


def test_get_pdf_stats_empty_document():
    assert get_pdf_stats({}) == {"pages": 0, "words": 0}


def test_get_pdf_stats_on_real_extraction(sample_pdf):
    stats = get_pdf_stats(extract_text(sample_pdf))
    expected_words = sum(len(text.split()) for text in SAMPLE_PAGES)
    assert stats == {"pages": 3, "words": expected_words}


# ---------- save_text ----------

def test_save_text_writes_page_markers_in_order(tmp_path):
    out = tmp_path / "out.txt"
    save_text({1: "first page", 2: "second page"}, out)
    content = out.read_text(encoding="utf-8")
    assert content.index("===== PAGE 1 =====") < content.index("first page")
    assert content.index("first page") < content.index("===== PAGE 2 =====")
    assert content.index("===== PAGE 2 =====") < content.index("second page")


# ---------- download_pdf (no network: uses file:// URLs) ----------

def test_download_pdf_saves_into_pdf_dir(tmp_data_dir, sample_pdf):
    path = download_pdf(sample_pdf.as_uri(), "paper.pdf")
    assert path == config.PDF_DIR / "paper.pdf"
    assert path.read_bytes() == sample_pdf.read_bytes()


def test_download_pdf_skips_existing_file(tmp_data_dir, sample_pdf, monkeypatch):
    download_pdf(sample_pdf.as_uri(), "paper.pdf")

    def fail(*args, **kwargs):
        raise AssertionError("should not download again")

    monkeypatch.setattr(urllib.request, "urlretrieve", fail)
    path = download_pdf(sample_pdf.as_uri(), "paper.pdf")
    assert path.exists()


def test_download_pdf_bad_url_raises_and_leaves_no_file(tmp_data_dir, tmp_path):
    missing = (tmp_path / "missing.pdf").as_uri()
    with pytest.raises(urllib.error.URLError):
        download_pdf(missing, "paper.pdf")
    assert not (config.PDF_DIR / "paper.pdf").exists()


@pytest.mark.parametrize("bad_name", ["paper.txt", "../paper.pdf", "dir/paper.pdf", ".pdf"])
def test_download_pdf_rejects_bad_filenames(tmp_data_dir, sample_pdf, bad_name):
    with pytest.raises(ValueError):
        download_pdf(sample_pdf.as_uri(), bad_name)


# ---------- the real paper, if it has been downloaded ----------

REAL_PDF = config.PDF_DIR / "attention_is_all_you_need.pdf"


@pytest.mark.real_pdf
@pytest.mark.skipif(not REAL_PDF.exists(), reason="real paper not downloaded")
def test_real_paper_parses_correctly():
    pages = extract_text(REAL_PDF)
    assert len(pages) == 15
    assert "Attention Is All You Need" in pages[1]
    assert "Scaled Dot-Product Attention" in pages[4]
