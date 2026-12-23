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


# ---------- chunking ----------

import pymupdf

from app.library import chunk_paper


def test_add_chunks_the_paper(tmp_data_dir, client):
    row = add_from_arxiv("1706.03762", client=client)
    assert row["chunk_count"] >= 1
    chunks = database.get_chunks(row["id"])
    assert "Transformers use self attention" in chunks[0]["text"]
    assert chunks[-1]["page_end"] == 3


def test_add_without_download_has_no_chunks(tmp_data_dir, client):
    assert add_from_arxiv("1706.03762", download=False, client=client)["chunk_count"] == 0


def test_adding_again_does_not_rechunk(tmp_data_dir, client):
    row = add_from_arxiv("1706.03762", client=client)
    ids_before = [c["id"] for c in database.get_chunks(row["id"])]
    add_from_arxiv("1706.03762", client=client)
    assert [c["id"] for c in database.get_chunks(row["id"])] == ids_before


def test_adding_again_chunks_a_paper_that_has_none(tmp_data_dir, client):
    row = add_from_arxiv("1706.03762", client=client)
    database.replace_chunks(row["id"], [])
    assert add_from_arxiv("1706.03762", client=client)["chunk_count"] >= 1


def test_chunk_paper_rebuilds_with_new_settings(tmp_data_dir, client):
    row = add_from_arxiv("1706.03762", client=client)
    assert chunk_paper("1706.03762", chunk_size=3, overlap=0) > row["chunk_count"]
    assert all(c["word_count"] <= 3 for c in database.get_chunks(row["id"]))


def test_chunk_paper_unknown_paper(tmp_data_dir):
    database.create_database()
    with pytest.raises(KeyError):
        chunk_paper("1706.03762")


def test_chunk_paper_without_pdf(tmp_data_dir, client):
    add_from_arxiv("1706.03762", download=False, client=client)
    with pytest.raises(FileNotFoundError):
        chunk_paper("1706.03762")


def _paper_with_pdf_file(tmp_path, content_writer):
    """Save a paper whose PDF file is whatever content_writer produces."""
    pdf = tmp_path / "custom.pdf"
    content_writer(pdf)
    database.create_database()
    database.add_paper({"arxiv_id": "1234.56789", "title": "Custom"})
    database.set_pdf_path("1234.56789", str(pdf))


def test_chunk_paper_corrupt_pdf_raises_value_error(tmp_data_dir, tmp_path):
    _paper_with_pdf_file(tmp_path, lambda p: p.write_bytes(b"not a pdf at all"))
    with pytest.raises(ValueError, match="could not read"):
        chunk_paper("1234.56789")


def test_chunk_paper_pdf_without_text_raises_value_error(tmp_data_dir, tmp_path):
    def blank_pdf(path):
        doc = pymupdf.open()
        doc.new_page()
        doc.save(path)
        doc.close()

    _paper_with_pdf_file(tmp_path, blank_pdf)
    with pytest.raises(ValueError, match="no text"):
        chunk_paper("1234.56789")


# ---------- embeddings ----------

from app.chunker import Chunk
from app.library import embed_missing


def test_add_embeds_every_chunk(tmp_data_dir, client, fake_embedder):
    row = add_from_arxiv("1706.03762", client=client)
    ids, vectors = database.load_embeddings(fake_embedder.model_name)
    assert len(ids) == row["chunk_count"]
    assert database.chunks_missing_embeddings(fake_embedder.model_name) == []


def test_rechunking_replaces_embeddings(tmp_data_dir, client, fake_embedder):
    add_from_arxiv("1706.03762", client=client)
    old_ids, _ = database.load_embeddings(fake_embedder.model_name)
    count = chunk_paper("1706.03762", chunk_size=4, overlap=0)
    new_ids, _ = database.load_embeddings(fake_embedder.model_name)
    assert len(new_ids) == count
    assert not set(old_ids.tolist()) & set(new_ids.tolist())


def test_chunking_uses_the_models_token_counts(tmp_data_dir, client, fake_embedder, monkeypatch):
    add_from_arxiv("1706.03762", download=False, client=client)
    add_from_arxiv("1706.03762", client=client)
    one_per_word = chunk_paper("1706.03762", chunk_size=6, overlap=0)
    monkeypatch.setattr(fake_embedder, "count_tokens", lambda word: 3)
    three_per_word = chunk_paper("1706.03762", chunk_size=6, overlap=0)
    assert three_per_word > one_per_word


def test_chunk_size_above_model_limit_is_refused(tmp_data_dir, client, fake_embedder):
    add_from_arxiv("1706.03762", client=client)
    with pytest.raises(ValueError, match="too large: the embedding model reads"):
        chunk_paper("1706.03762", chunk_size=fake_embedder.max_tokens + 1)
    assert database.count_chunks(database.get_paper("1706.03762")["id"]) >= 1  # old chunks kept


def test_add_embeds_chunks_saved_without_embeddings(tmp_data_dir, client, fake_embedder):
    row = add_from_arxiv("1706.03762", client=client)
    database.replace_chunks(row["id"], [Chunk(0, "Saved before embeddings existed.", 1, 1)])
    assert len(database.chunks_missing_embeddings(fake_embedder.model_name)) == 1
    add_from_arxiv("1706.03762", client=client)
    assert database.chunks_missing_embeddings(fake_embedder.model_name) == []


def test_embed_missing_works_in_batches(tmp_data_dir, client, fake_embedder):
    row = add_from_arxiv("1706.03762", client=client)
    database.replace_chunks(row["id"], [Chunk(i, f"Chunk number {i}.", 1, 1) for i in range(5)])
    fake_embedder.encoded.clear()
    assert embed_missing(batch_size=2) == 5
    assert [len(batch) for batch in fake_embedder.encoded] == [2, 2, 1]
    assert embed_missing() == 0   # nothing left to do


# ---------- automatic chunk settings ----------

from app import config
from app.library import chunk_settings


@pytest.fixture
def auto_settings(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", None)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", None)


def test_auto_uses_the_embedding_models_limit(auto_settings, no_reranker, fake_embedder, monkeypatch):
    monkeypatch.setattr(fake_embedder, "max_tokens", 510)
    assert chunk_settings() == (510, 102)        # overlap = 20%


def test_auto_follows_a_smaller_model(auto_settings, fake_embedder, monkeypatch):
    monkeypatch.setattr(fake_embedder, "max_tokens", 254)
    assert chunk_settings() == (254, 50)         # smaller than the reranker's room


def test_auto_is_capped_for_long_context_models(auto_settings, no_reranker, fake_embedder, monkeypatch):
    monkeypatch.setattr(fake_embedder, "max_tokens", 8190)
    assert chunk_settings() == (config.AUTO_CHUNK_CEILING, int(config.AUTO_CHUNK_CEILING * 0.2))


def test_auto_leaves_room_for_the_question_in_the_reranker(auto_settings, fake_embedder,
                                                            fake_reranker, monkeypatch):
    # bge reads 510 tokens, but the reranker reads 512 for question + chunk:
    # 512 - 3 special tokens - 64 reserved for the question = 445
    monkeypatch.setattr(fake_embedder, "max_tokens", 510)
    assert chunk_settings() == (445, 89)


def test_room_for_the_question_is_a_setting(auto_settings, fake_embedder, monkeypatch):
    monkeypatch.setattr(fake_embedder, "max_tokens", 510)
    monkeypatch.setattr(config, "RERANK_QUERY_TOKENS", 32)
    assert chunk_settings()[0] == 477


def test_too_large_size_names_the_reranker(auto_settings, fake_embedder, monkeypatch):
    monkeypatch.setattr(fake_embedder, "max_tokens", 510)
    with pytest.raises(ValueError, match="reranker"):
        chunk_settings(500)


def test_tokens_counted_by_the_hungrier_tokenizer(fake_embedder, fake_reranker, monkeypatch):
    from app.library import count_chunk_tokens
    monkeypatch.setattr(fake_embedder, "count_tokens", lambda word: 1)
    monkeypatch.setattr(fake_reranker, "count_tokens", lambda word: 3)
    assert count_chunk_tokens("word") == 3


def test_without_reranker_only_the_embedder_counts(no_reranker, fake_embedder, monkeypatch):
    from app.library import count_chunk_tokens
    monkeypatch.setattr(fake_embedder, "count_tokens", lambda word: 2)
    assert count_chunk_tokens("word") == 2


def test_settings_from_env_are_used(fake_embedder, monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 200)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 30)
    assert chunk_settings() == (200, 30)


def test_auto_overlap_with_fixed_size(auto_settings, monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 100)
    assert chunk_settings() == (100, 20)


def test_arguments_beat_settings(fake_embedder, monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 200)
    assert chunk_settings(50, 5) == (50, 5)


@pytest.mark.parametrize("size, overlap", [(600, None), (100, 100), (100, -1)])
def test_settings_the_model_cannot_use_are_refused(auto_settings, fake_embedder, size, overlap):
    with pytest.raises(ValueError):
        chunk_settings(size, overlap)


def test_chunk_paper_with_auto_settings(tmp_data_dir, client, auto_settings, fake_embedder, monkeypatch):
    monkeypatch.setattr(fake_embedder, "max_tokens", 5)
    add_from_arxiv("1706.03762", client=client)
    chunks = database.get_chunks(database.get_paper("1706.03762")["id"])
    assert len(chunks) > 1
    assert all(c["word_count"] <= 5 for c in chunks)   # fake model: 1 token per word


def test_chunks_too_long_for_a_new_model_are_rechunked(tmp_data_dir, client, auto_settings,
                                                        fake_embedder, monkeypatch):
    # Chunked for a model that reads a lot...
    add_from_arxiv("1706.03762", client=client)
    paper_id = database.get_paper("1706.03762")["id"]
    assert database.count_chunks(paper_id) == 1

    # ...then the user switches to a model that reads only 5 tokens
    monkeypatch.setattr(fake_embedder, "model_name", "small-model")
    monkeypatch.setattr(fake_embedder, "max_tokens", 5)
    embed_missing()

    chunks = database.get_chunks(paper_id)
    assert len(chunks) > 1
    assert all(c["word_count"] <= 5 for c in chunks)
    assert database.chunks_missing_embeddings("small-model") == []


def test_chunks_that_fit_a_new_model_are_kept(tmp_data_dir, client, auto_settings,
                                              fake_embedder, monkeypatch):
    add_from_arxiv("1706.03762", client=client)
    paper_id = database.get_paper("1706.03762")["id"]
    ids_before = [c["id"] for c in database.get_chunks(paper_id)]

    monkeypatch.setattr(fake_embedder, "model_name", "bigger-model")
    assert embed_missing() == len(ids_before)
    assert [c["id"] for c in database.get_chunks(paper_id)] == ids_before


# ---- cleaning before chunking ---------------------------------------------------------

from app import library

def _all_chunk_text(row):
    return "\n".join(c["text"] for c in database.get_chunks(row["id"]))


def _fake_pages(monkeypatch, pages):
    monkeypatch.setattr(library, "extract_text", lambda path: dict(pages))


NOISY_PAGES = {
    1: "Jane Doe\njane@uni.edu\nAbstract\nWe study attention.",
    2: "Attention relates positions in a sequence.",
    3: "The encoder has six layers.\nReferences\n[1] A. Author. Title one. 2017.\n"
       "[2] B. Author. Title two. 2018.\n[3] C. Author. Title three. 2019.",
}


def test_chunk_paper_cleans_front_matter_and_references(tmp_data_dir, client, monkeypatch):
    row = add_from_arxiv("1706.03762", client=client)
    _fake_pages(monkeypatch, NOISY_PAGES)
    chunk_paper("1706.03762")
    text = _all_chunk_text(row)
    assert "We study attention." in text and "six layers" in text
    assert "jane@uni.edu" not in text and "Title two" not in text
    assert text.startswith(database.get_paper("1706.03762")["title"])   # title kept


def test_chunk_paper_clean_false_keeps_raw_text(tmp_data_dir, client, monkeypatch):
    row = add_from_arxiv("1706.03762", client=client)
    _fake_pages(monkeypatch, NOISY_PAGES)
    chunk_paper("1706.03762", clean=False)
    text = _all_chunk_text(row)
    assert "jane@uni.edu" in text and "Title two" in text


def test_chunk_paper_falls_back_to_raw_text_if_cleaning_removes_too_much(tmp_data_dir, client, monkeypatch):
    row = add_from_arxiv("1706.03762", client=client)
    _fake_pages(monkeypatch, NOISY_PAGES)
    monkeypatch.setattr(library.cleaner, "clean_pages",
                        lambda pages, title=None: ({n: "" for n in pages}, None))
    chunk_paper("1706.03762")
    assert "Title two" in _all_chunk_text(row)          # raw text used, not an empty paper


def test_add_cleans_too(tmp_data_dir, client, monkeypatch):
    _fake_pages(monkeypatch, NOISY_PAGES)
    row = add_from_arxiv("1706.03762", client=client)
    assert "jane@uni.edu" not in _all_chunk_text(row)
