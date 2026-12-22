import sqlite3

import pytest

from app import config
from app.arxiv_client import Paper
from app.database import (
    LEGACY_TABLE,
    add_paper,
    create_database,
    get_paper,
    insert_paper,
    list_papers,
    set_pdf_path,
    view_papers,
)


def test_create_database_creates_file(tmp_data_dir):
    create_database()
    assert config.DB_PATH.exists()


def test_create_database_is_idempotent(tmp_data_dir):
    create_database()
    insert_paper("Paper A", "Author A", "data/pdfs/a.pdf")
    create_database()  # must not wipe existing rows
    assert len(view_papers()) == 1


def test_new_database_is_empty(tmp_data_dir):
    create_database()
    assert view_papers() == []


def test_insert_and_view_roundtrip(tmp_data_dir):
    create_database()
    insert_paper("Attention Is All You Need", "Ashish Vaswani", "data/pdfs/attn.pdf")
    assert view_papers() == [
        (1, "Attention Is All You Need", "Ashish Vaswani", "data/pdfs/attn.pdf")
    ]


def test_ids_increase_in_insert_order(tmp_data_dir):
    create_database()
    insert_paper("First", "A", "a.pdf")
    insert_paper("Second", "B", "b.pdf")
    rows = view_papers()
    assert [row[0] for row in rows] == [1, 2]
    assert [row[1] for row in rows] == ["First", "Second"]


@pytest.mark.parametrize("title", ["", "   ", None])
def test_insert_rejects_empty_title(tmp_data_dir, title):
    create_database()
    with pytest.raises(ValueError):
        insert_paper(title, "Author", "a.pdf")
    assert view_papers() == []


def test_insert_rejects_empty_pdf_path(tmp_data_dir):
    create_database()
    with pytest.raises(ValueError):
        insert_paper("Title", "Author", "")


# ---------- arXiv papers (new schema) ----------

PAPER = Paper(
    arxiv_id="1706.03762",
    title="Attention Is All You Need",
    authors=["Ashish Vaswani", "Noam Shazeer"],
    abstract="The dominant sequence transduction models.",
    published="2017-06-12",
    pdf_url="https://arxiv.org/pdf/1706.03762v7",
    primary_category="cs.CL",
)


def test_add_paper_roundtrip(tmp_data_dir):
    create_database()
    paper_id, created = add_paper(PAPER)
    assert (paper_id, created) == (1, True)

    row = get_paper("1706.03762")
    for field, value in PAPER.to_dict().items():
        assert row[field] == value
    assert row["id"] == 1
    assert row["pdf_path"] is None
    assert row["added_at"]


def test_add_paper_accepts_a_dict(tmp_data_dir):
    create_database()
    add_paper(PAPER.to_dict())
    assert get_paper("1706.03762")["title"] == PAPER.title


def test_add_paper_twice_does_not_duplicate(tmp_data_dir):
    create_database()
    first = add_paper(PAPER)
    second = add_paper(PAPER)
    assert first == (1, True)
    assert second == (1, False)
    assert len(list_papers()) == 1


def test_get_paper_missing_returns_none(tmp_data_dir):
    create_database()
    assert get_paper("0000.00000") is None


def test_list_papers_in_insert_order(tmp_data_dir):
    create_database()
    add_paper(PAPER)
    add_paper(Paper("2005.11401", "RAG", ["Patrick Lewis"], "", "2020-05-22", "u"))
    assert [p["arxiv_id"] for p in list_papers()] == ["1706.03762", "2005.11401"]


def test_add_paper_with_missing_optional_fields(tmp_data_dir):
    create_database()
    add_paper({"arxiv_id": "2005.11401", "title": "RAG"})
    row = get_paper("2005.11401")
    assert row["authors"] == []
    assert row["abstract"] == ""


@pytest.mark.parametrize("bad", [{"title": "No ID"}, {"arxiv_id": "", "title": "x"},
                                 {"arxiv_id": "1.2", "title": ""}, {"arxiv_id": "1.2", "title": "  "}])
def test_add_paper_rejects_missing_id_or_title(tmp_data_dir, bad):
    create_database()
    with pytest.raises(ValueError):
        add_paper(bad)
    assert list_papers() == []


def test_set_pdf_path(tmp_data_dir):
    create_database()
    add_paper(PAPER)
    set_pdf_path("1706.03762", "data/pdfs/1706.03762.pdf")
    assert get_paper("1706.03762")["pdf_path"] == "data/pdfs/1706.03762.pdf"


def test_set_pdf_path_unknown_paper_raises(tmp_data_dir):
    create_database()
    with pytest.raises(KeyError):
        set_pdf_path("0000.00000", "x.pdf")


def test_old_and_new_functions_share_one_table(tmp_data_dir):
    create_database()
    insert_paper("Manual paper", "Someone", "data/pdfs/manual.pdf")
    add_paper(PAPER)
    assert [row[1] for row in view_papers()] == ["Manual paper", PAPER.title]
    assert view_papers()[1][2] == "Ashish Vaswani, Noam Shazeer"
    assert list_papers()[0]["arxiv_id"] is None


# ---------- upgrading a database with the old schema ----------

def _make_old_database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE papers(id INTEGER PRIMARY KEY AUTOINCREMENT,"
                     " title TEXT, authors TEXT, pdf_path TEXT)")
        conn.execute("INSERT INTO papers (title, authors, pdf_path) VALUES"
                     " ('Old paper', 'Old author', 'pdf_cache/old.pdf')")


def test_old_schema_is_kept_as_legacy_table(tmp_data_dir):
    _make_old_database(config.DB_PATH)
    create_database()

    with sqlite3.connect(config.DB_PATH) as conn:
        old_rows = conn.execute(f"SELECT title, authors FROM {LEGACY_TABLE}").fetchall()
    assert old_rows == [("Old paper", "Old author")]

    assert list_papers() == []
    add_paper(PAPER)
    assert get_paper("1706.03762") is not None


def test_upgrade_happens_only_once(tmp_data_dir):
    _make_old_database(config.DB_PATH)
    create_database()
    add_paper(PAPER)
    create_database()  # new schema already in place: nothing moves
    assert len(list_papers()) == 1
