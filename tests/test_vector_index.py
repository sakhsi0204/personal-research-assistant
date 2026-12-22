import json

import numpy as np
import pytest

from app import config, database, library, vector_index
from app.chunker import Chunk
from app.vector_index import VectorIndex, dense_search, get_index

PAPERS = {
    "1111.11111": ["Dropout rate of the model was 0.1 during training.",
                   "The attention scores are scaled by the key dimension.",
                   "BLEU score on English to German translation was 28.4."],
    "2222.22222": ["Retrieval picks documents for the generator.",
                   "Memorization in diffusion models copies training images."],
}


@pytest.fixture
def library_with_chunks(tmp_data_dir):
    """Two papers with chunks and (fake) embeddings."""
    database.create_database(quiet=True)
    for arxiv_id, texts in PAPERS.items():
        paper_id, _ = database.add_paper({"arxiv_id": arxiv_id, "title": f"Paper {arxiv_id}"})
        database.replace_chunks(paper_id, [Chunk(i, t, i + 1, i + 1) for i, t in enumerate(texts)])
    library.embed_missing()


# ---------- dense_search ----------

def test_best_match_comes_first(library_with_chunks):
    results = dense_search("what was the dropout rate", top_k=3)
    assert results[0]["text"] == PAPERS["1111.11111"][0]
    assert results[0]["arxiv_id"] == "1111.11111"
    assert results[0]["title"] == "Paper 1111.11111"
    assert results[0]["page_start"] == 1


def test_scores_are_sorted_and_bounded(library_with_chunks):
    scores = [r["score"] for r in dense_search("training images and documents", top_k=5)]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= s <= 1.0001 for s in scores)


def test_top_k_limits_results(library_with_chunks):
    assert len(dense_search("model", top_k=2)) == 2
    assert len(dense_search("model", top_k=100)) == 5  # only 5 chunks exist


def test_default_top_k_comes_from_config(library_with_chunks, monkeypatch):
    monkeypatch.setattr(config, "TOP_K", 1)
    assert len(dense_search("model")) == 1


def test_search_limited_to_some_papers(library_with_chunks):
    results = dense_search("dropout rate", top_k=10, arxiv_ids=["2222.22222"])
    assert {r["arxiv_id"] for r in results} == {"2222.22222"}
    assert len(results) == 2


def test_search_unknown_paper_raises(library_with_chunks):
    with pytest.raises(KeyError):
        dense_search("anything", arxiv_ids=["9999.99999"])


def test_search_paper_without_chunks_returns_nothing(library_with_chunks):
    database.add_paper({"arxiv_id": "3333.33333", "title": "Empty"})
    assert dense_search("anything", arxiv_ids=["3333.33333"]) == []


def test_search_empty_library(tmp_data_dir):
    database.create_database(quiet=True)
    assert dense_search("anything") == []


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_raises(library_with_chunks, query):
    with pytest.raises(ValueError):
        dense_search(query)


def test_invalid_top_k_raises(library_with_chunks):
    with pytest.raises(ValueError):
        get_index().search(np.zeros(64, dtype=np.float32), top_k=0)


# ---------- the saved index ----------

def test_index_is_built_then_reused(library_with_chunks):
    index = VectorIndex("fake-model")
    assert index.load() == "rebuilt"
    assert index.load() == "memory"
    assert VectorIndex("fake-model").load() == "disk"   # a fresh process reads the file


def test_index_files_are_saved(library_with_chunks):
    VectorIndex("fake-model").load()
    assert (config.INDEX_DIR / "fake-model.faiss").exists()
    meta = json.loads((config.INDEX_DIR / "fake-model.json").read_text())
    assert meta["count"] == 5
    assert meta["fingerprint"] == database.embeddings_fingerprint("fake-model")


def test_index_rebuilds_when_library_changes(library_with_chunks):
    VectorIndex("fake-model").load()
    paper = database.get_paper("2222.22222")
    database.replace_chunks(paper["id"], [Chunk(0, "Brand new chunk about cats.", 1, 1)])
    library.embed_missing()

    index = VectorIndex("fake-model")
    assert index.load() == "rebuilt"
    assert index.index.ntotal == 4
    assert dense_search("cats", top_k=1)[0]["text"] == "Brand new chunk about cats."


def test_shared_index_notices_changes_between_searches(library_with_chunks):
    dense_search("dropout")
    paper = database.get_paper("1111.11111")
    database.replace_chunks(paper["id"], [Chunk(0, "Only chunk now.", 1, 1)])
    library.embed_missing()
    texts = [r["text"] for r in dense_search("dropout", top_k=10)]
    assert PAPERS["1111.11111"][0] not in texts
    assert "Only chunk now." in texts


def test_damaged_metadata_file_triggers_rebuild(library_with_chunks):
    VectorIndex("fake-model").load()
    (config.INDEX_DIR / "fake-model.json").write_text("not json")
    assert VectorIndex("fake-model").load() == "rebuilt"


def test_results_from_disk_match_fresh_build(library_with_chunks):
    query = np.asarray(vector_index.get_embedder().encode(["attention scores"])[0])
    fresh = VectorIndex("fake-model")
    fresh.rebuild()
    from_disk = VectorIndex("fake-model")
    assert from_disk.load() == "disk"
    assert fresh.search(query, 5) == from_disk.search(query, 5)


def test_index_file_removed_when_no_embeddings_left(library_with_chunks):
    VectorIndex("fake-model").load()
    for arxiv_id in PAPERS:
        database.replace_chunks(database.get_paper(arxiv_id)["id"], [])
    index = VectorIndex("fake-model")
    assert index.load() == "rebuilt"
    assert not (config.INDEX_DIR / "fake-model.faiss").exists()
    assert index.search(np.zeros(64, dtype=np.float32), 3) == []


def test_each_model_has_its_own_index(library_with_chunks):
    other = VectorIndex("other/model name")
    other.load()
    assert other.index is None   # no embeddings for that model
    assert other.index_path.name == "other_model_name.faiss"


def test_index_search_never_returns_placeholder_ids(library_with_chunks):
    # FAISS pads missing results with id -1 when top_k is larger than the index
    query = np.asarray(vector_index.get_embedder().encode(["model"])[0])
    hits = VectorIndex("fake-model").search(query, top_k=100)
    ids = [chunk_id for chunk_id, _ in hits]
    assert len(ids) == 5
    assert -1 not in ids
    assert set(ids) == set(database.load_embeddings("fake-model")[0].tolist())
