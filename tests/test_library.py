import sqlite3

import pytest

from app import config, database
from app.library import add_from_arxiv, pdf_filename, resolve_pdf_path, to_stored_path
from tests.conftest import FakeClient, make_result


@pytest.fixture
def client(sample_pdf):
    """arXiv returns the Transformer paper, with its PDF 'hosted' locally."""
    return FakeClient(results_by_id={
        "1706.03762": make_result(pdf_href=sample_pdf.as_uri())
    })


def test_add_saves_metadata_and_downloads_pdf(tmp_data_dir, client, sample_pdf):
    row = add_from_arxiv("1706.03762", client=client)

    assert row["arxiv_id"] == "1706.03762"
    assert row["title"] == "Attention Is All You Need"
    assert row["authors"] == ["Ashish Vaswani", "Noam Shazeer"]

    pdf = resolve_pdf_path(row["pdf_path"])
    assert pdf == config.PDF_DIR / "1706.03762.pdf"
    assert pdf.read_bytes() == sample_pdf.read_bytes()


def test_add_accepts_urls_and_versions(tmp_data_dir, client):
    row = add_from_arxiv("https://arxiv.org/abs/1706.03762v7", client=client)
    assert row["arxiv_id"] == "1706.03762"


def test_adding_twice_keeps_one_row_and_skips_arxiv(tmp_data_dir, client):
    add_from_arxiv("1706.03762", client=client)
    add_from_arxiv("1706.03762v7", client=client)

    assert len(database.list_papers()) == 1
    assert len(client.searches) == 1  # second call used the database


def test_no_download_saves_metadata_only(tmp_data_dir, client):
    row = add_from_arxiv("1706.03762", download=False, client=client)
    assert row["pdf_path"] is None
    assert not config.PDF_DIR.joinpath("1706.03762.pdf").exists()


def test_later_add_downloads_missing_pdf(tmp_data_dir, client):
    add_from_arxiv("1706.03762", download=False, client=client)
    row = add_from_arxiv("1706.03762", client=client)
    assert resolve_pdf_path(row["pdf_path"]).is_file()


def test_deleted_pdf_is_downloaded_again(tmp_data_dir, client):
    row = add_from_arxiv("1706.03762", client=client)
    resolve_pdf_path(row["pdf_path"]).unlink()

    row = add_from_arxiv("1706.03762", client=client)
    assert resolve_pdf_path(row["pdf_path"]).is_file()


def test_unknown_paper_raises_and_saves_nothing(tmp_data_dir):
    with pytest.raises(LookupError):
        add_from_arxiv("9999.99999", client=FakeClient())
    assert database.list_papers() == []


def test_invalid_id_raises_value_error(tmp_data_dir, client):
    with pytest.raises(ValueError):
        add_from_arxiv("not-an-id", client=client)
    assert client.searches == []


def test_failed_download_keeps_paper_and_can_retry(tmp_data_dir, tmp_path, sample_pdf):
    broken = FakeClient(results_by_id={
        "1706.03762": make_result(pdf_href=(tmp_path / "missing.pdf").as_uri())
    })
    with pytest.raises(OSError):
        add_from_arxiv("1706.03762", client=broken)

    saved = database.get_paper("1706.03762")
    assert saved is not None
    assert saved["pdf_path"] is None

    # Fix the URL (as if the network came back) and retry
    database_url_fix(saved["arxiv_id"], sample_pdf.as_uri())
    row = add_from_arxiv("1706.03762", client=broken)
    assert resolve_pdf_path(row["pdf_path"]).is_file()


def database_url_fix(arxiv_id, url):
    with sqlite3.connect(database.DB_NAME) as conn:
        conn.execute("UPDATE papers SET pdf_url = ? WHERE arxiv_id = ?", (url, arxiv_id))


# ---------- helpers ----------

@pytest.mark.parametrize(
    "arxiv_id, expected",
    [("1706.03762", "1706.03762.pdf"), ("hep-th/9901001", "hep-th_9901001.pdf")],
)
def test_pdf_filename(arxiv_id, expected):
    assert pdf_filename(arxiv_id) == expected


def test_paths_inside_project_are_stored_relative():
    stored = to_stored_path(config.PROJECT_ROOT / "data" / "pdfs" / "x.pdf")
    assert stored == "data/pdfs/x.pdf"
    assert resolve_pdf_path(stored) == config.PROJECT_ROOT / "data" / "pdfs" / "x.pdf"


def test_paths_outside_project_are_stored_absolute(tmp_path):
    stored = to_stored_path(tmp_path / "x.pdf")
    assert stored == str(tmp_path / "x.pdf")
    assert resolve_pdf_path(stored) == tmp_path / "x.pdf"
