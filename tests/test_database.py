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


# ---------- chunks ----------

from app.chunker import Chunk
from app.database import count_chunks, get_chunks, replace_chunks

CHUNKS = [Chunk(0, "First chunk text.", 1, 1), Chunk(1, "Second chunk spans pages.", 1, 2)]


def _saved_paper_id():
    create_database()
    paper_id, _ = add_paper(PAPER)
    return paper_id


def test_replace_and_get_chunks(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)

    rows = get_chunks(paper_id)
    assert [(r["chunk_index"], r["text"], r["page_start"], r["page_end"], r["word_count"])
            for r in rows] == [(0, "First chunk text.", 1, 1, 3),
                               (1, "Second chunk spans pages.", 1, 2, 4)]
    assert count_chunks(paper_id) == 2


def test_replace_chunks_accepts_dicts(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, [{"index": 0, "text": "Hi.", "page_start": 2, "page_end": 2}])
    assert get_chunks(paper_id)[0]["page_start"] == 2


def test_replace_chunks_overwrites_old_chunks(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    replace_chunks(paper_id, [Chunk(0, "Only one now.", 3, 3)])
    assert [r["text"] for r in get_chunks(paper_id)] == ["Only one now."]


def test_bad_chunk_leaves_old_chunks_untouched(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    with pytest.raises(ValueError):
        replace_chunks(paper_id, [Chunk(0, "Fine.", 1, 1), Chunk(1, "   ", 1, 1)])
    with pytest.raises(ValueError):
        replace_chunks(paper_id, [Chunk(0, "Pages backwards.", 3, 2)])
    assert count_chunks(paper_id) == 2


def test_chunks_for_unknown_paper_raise(tmp_data_dir):
    create_database()
    with pytest.raises(KeyError):
        replace_chunks(999, CHUNKS)


def test_chunks_are_kept_per_paper(tmp_data_dir):
    paper_id = _saved_paper_id()
    other_id, _ = add_paper(Paper("2005.11401", "RAG", [], "", "2020-05-22", "u"))
    replace_chunks(paper_id, CHUNKS)
    replace_chunks(other_id, [Chunk(0, "Other paper.", 1, 1)])
    assert count_chunks(paper_id) == 2
    assert count_chunks(other_id) == 1
    assert get_chunks(999) == []


def test_list_papers_includes_chunk_count(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    add_paper(Paper("2005.11401", "RAG", [], "", "2020-05-22", "u"))
    assert [p["chunk_count"] for p in list_papers()] == [2, 0]


def test_create_database_adds_chunks_table_to_existing_database(tmp_data_dir):
    # A library created before chunks existed gets the table on the next start
    create_database()
    with sqlite3.connect(config.DB_PATH) as conn:
        conn.execute("DROP TABLE chunks")
    create_database()
    paper_id, _ = add_paper(PAPER)
    replace_chunks(paper_id, CHUNKS)
    assert count_chunks(paper_id) == 2


# ---------- embeddings ----------

import numpy as np

from app.database import (
    chunk_ids_for_papers,
    chunks_missing_embeddings,
    embeddings_fingerprint,
    get_chunks_by_ids,
    load_embeddings,
    save_embeddings,
)


def _chunk_ids(paper_id):
    return [c["id"] for c in get_chunks(paper_id)]


def test_save_and_load_embeddings(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    ids = _chunk_ids(paper_id)
    vectors = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    save_embeddings("m", ids, vectors)

    loaded_ids, loaded = load_embeddings("m")
    assert loaded_ids.tolist() == ids
    assert loaded.dtype == np.float32
    assert np.array_equal(loaded, vectors)


def test_load_embeddings_when_none(tmp_data_dir):
    create_database()
    ids, vectors = load_embeddings("m")
    assert len(ids) == 0 and vectors.size == 0


def test_save_embeddings_needs_one_vector_per_chunk(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    with pytest.raises(ValueError):
        save_embeddings("m", _chunk_ids(paper_id), np.zeros((1, 3)))


def test_missing_embeddings_are_listed_per_model_and_paper(tmp_data_dir):
    paper_id = _saved_paper_id()
    other_id, _ = add_paper(Paper("2005.11401", "RAG", [], "", "2020-05-22", "u"))
    replace_chunks(paper_id, CHUNKS)
    replace_chunks(other_id, [Chunk(0, "Other.", 1, 1)])
    first = _chunk_ids(paper_id)[0]
    save_embeddings("m", [first], np.zeros((1, 3)))

    assert [c["id"] for c in chunks_missing_embeddings("m")] == _chunk_ids(paper_id)[1:] + _chunk_ids(other_id)
    assert [c["text"] for c in chunks_missing_embeddings("m", paper_id)] == ["Second chunk spans pages."]
    assert len(chunks_missing_embeddings("other-model")) == 3


def test_rechunking_deletes_old_embeddings(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    save_embeddings("m", _chunk_ids(paper_id), np.zeros((2, 3)))
    replace_chunks(paper_id, [Chunk(0, "New.", 1, 1)])

    ids, _ = load_embeddings("m")
    assert len(ids) == 0
    assert len(chunks_missing_embeddings("m")) == 1


def test_fingerprint_changes_only_when_embeddings_change(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    empty = embeddings_fingerprint("m")
    save_embeddings("m", _chunk_ids(paper_id), np.zeros((2, 3)))
    full = embeddings_fingerprint("m")

    assert full != empty
    assert embeddings_fingerprint("m") == full           # stable
    assert embeddings_fingerprint("other") == empty      # per model

    replace_chunks(paper_id, CHUNKS)                     # same text, new chunk ids
    save_embeddings("m", _chunk_ids(paper_id), np.zeros((2, 3)))
    assert embeddings_fingerprint("m") not in (empty, full)


def test_get_chunks_by_ids_includes_paper(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    first, second = _chunk_ids(paper_id)
    found = get_chunks_by_ids([second, 999])
    assert list(found) == [second]
    assert found[second]["arxiv_id"] == "1706.03762"
    assert found[second]["title"] == PAPER.title
    assert get_chunks_by_ids([]) == {}


def test_chunk_ids_for_papers(tmp_data_dir):
    paper_id = _saved_paper_id()
    replace_chunks(paper_id, CHUNKS)
    assert chunk_ids_for_papers([paper_id]) == _chunk_ids(paper_id)
    assert chunk_ids_for_papers([999]) == []
    assert chunk_ids_for_papers([]) == []
