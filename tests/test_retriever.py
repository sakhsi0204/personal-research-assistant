import pytest

from app import config, database, library, retriever, vector_index
from app.chunker import Chunk
from app.retriever import BM25Index, LuceneBM25, reciprocal_rank_fusion, search, tokenize

PAPERS = {
    "1111.11111": ["We used a dropout rate Pdrop = 0.1 for the base model.",
                   "The encoder is a stack of N = 6 identical layers.",
                   "Training used the Adam optimizer with warmup_steps = 4000."],
    "2222.22222": ["Retrieval picks documents for the generator.",
                   "The dot-product attention is scaled by the key dimension."],
}


@pytest.fixture
def library_with_chunks(tmp_data_dir):
    database.create_database(quiet=True)
    for arxiv_id, texts in PAPERS.items():
        paper_id, _ = database.add_paper({"arxiv_id": arxiv_id, "title": f"Paper {arxiv_id}"})
        database.replace_chunks(paper_id, [Chunk(i, t, i + 1, i + 1) for i, t in enumerate(texts)])
    library.embed_missing()
    retriever._bm25_index.__init__()      # forget chunks from other tests


def chunk_id_of(text):
    for chunk in database.all_chunks():
        if chunk["text"] == text:
            return chunk["id"]
    raise AssertionError(text)


# ---------- tokenize ----------

def test_tokenize_lowercases_and_drops_common_words():
    assert tokenize("The Encoder IS a Stack") == ["encoder", "stack"]


def test_tokenize_keeps_joined_terms_and_their_parts():
    assert tokenize("warmup_steps dot-product") == ["warmup_steps", "warmup", "steps",
                                                    "dot-product", "dot", "product"]


def test_tokenize_keeps_numbers_and_symbols_names():
    assert tokenize("Pdrop = 0.1, N = 6") == ["pdrop", "0.1", "0", "1", "n", "6"]


def test_tokenize_empty():
    assert tokenize("") == [] and tokenize("the of and") == []


# ---------- BM25 ----------

def test_lucene_bm25_never_penalises_a_match():
    # "model" is in every document: matching must still beat not matching
    bm25 = LuceneBM25([["self", "attention", "model"], ["dropout", "model"], ["cats"]])
    scores = bm25.get_scores(["model"])
    assert scores[0] > 0 and scores[1] > 0 and scores[2] == 0
    assert all(weight > 0 for weight in bm25.idf.values())


def test_lucene_bm25_one_document_library():
    assert LuceneBM25([["self", "attention"]]).get_scores(["attention"])[0] > 0


def test_rarer_terms_weigh_more():
    bm25 = LuceneBM25([["common", "rare"], ["common"], ["common"]])
    assert bm25.idf["rare"] > bm25.idf["common"] > 0


def test_bm25_finds_exact_terms(library_with_chunks):
    hits = BM25Index().search("what was Pdrop", top_n=5)
    assert hits[0][0] == chunk_id_of(PAPERS["1111.11111"][0])
    assert len(hits) == 1     # only chunks sharing a term are returned


def test_bm25_respects_chunk_filter(library_with_chunks):
    allowed = [chunk_id_of(t) for t in PAPERS["2222.22222"]]
    assert BM25Index().search("Pdrop", top_n=5, chunk_ids=allowed) == []


def test_bm25_top_n(library_with_chunks):
    assert len(BM25Index().search("the encoder dropout retrieval attention", top_n=2)) == 2


def test_bm25_query_of_only_common_words(library_with_chunks):
    assert BM25Index().search("the of and", top_n=5) == []


def test_bm25_empty_library(tmp_data_dir):
    database.create_database(quiet=True)
    assert BM25Index().search("anything", top_n=5) == []


def test_bm25_rebuilds_when_chunks_change(library_with_chunks):
    index = BM25Index()
    assert index.load() == "rebuilt"
    assert index.load() == "memory"
    paper = database.get_paper("2222.22222")
    database.replace_chunks(paper["id"], [Chunk(0, "Brand new text about cats.", 1, 1)])
    assert index.load() == "rebuilt"
    assert index.search("cats", 5)[0][0] == chunk_id_of("Brand new text about cats.")


# ---------- reciprocal rank fusion ----------

def test_rrf_scores_are_sums_of_reciprocal_ranks():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_rrf_rewards_agreement():
    # "shared" is 2nd and 1st; "x" and "y" are each 1st in only one list
    fused = [item for item, _ in reciprocal_rank_fusion([["x", "shared"], ["shared", "y"]])]
    assert fused[0] == "shared"


def test_rrf_ties_keep_first_seen_order():
    fused = [item for item, _ in reciprocal_rank_fusion([["a", "b"], ["b", "a"]])]
    assert fused == ["a", "b"]


def test_rrf_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []
    assert [i for i, _ in reciprocal_rank_fusion([["a"], []])] == ["a"]


def test_rrf_uses_configured_k(monkeypatch):
    monkeypatch.setattr(config, "RRF_K", 0)
    assert dict(reciprocal_rank_fusion([["a"]]))["a"] == pytest.approx(1.0)


# ---------- search ----------

def test_hybrid_combines_both_methods(library_with_chunks, monkeypatch, no_reranker):
    # Meaning search ranks the retrieval chunk first; keywords find the Pdrop chunk
    retrieval = chunk_id_of(PAPERS["2222.22222"][0])
    pdrop = chunk_id_of(PAPERS["1111.11111"][0])
    monkeypatch.setattr(vector_index, "dense_hits", lambda q, n, ids=None: [(retrieval, 0.9), (pdrop, 0.5)])
    results = search("Pdrop", top_k=2)
    assert [r["chunk_id"] for r in results] == [pdrop, retrieval]    # found by both beats one
    assert (results[0]["dense_rank"], results[0]["bm25_rank"]) == (2, 1)
    assert (results[1]["dense_rank"], results[1]["bm25_rank"]) == (1, None)


def test_dense_mode_ignores_keywords(library_with_chunks, monkeypatch, no_reranker):
    retrieval = chunk_id_of(PAPERS["2222.22222"][0])
    monkeypatch.setattr(vector_index, "dense_hits", lambda q, n, ids=None: [(retrieval, 0.9)])
    results = search("Pdrop", mode="dense")
    assert [r["chunk_id"] for r in results] == [retrieval]
    assert results[0]["bm25_rank"] is None


def test_bm25_mode_ignores_meaning(library_with_chunks, monkeypatch, no_reranker):
    def fail(*args):
        raise AssertionError("dense search should not run")
    monkeypatch.setattr(vector_index, "dense_hits", fail)
    results = search("Pdrop", mode="bm25")
    assert results[0]["text"] == PAPERS["1111.11111"][0]
    assert results[0]["dense_rank"] is None


def test_reranker_reorders_candidates(library_with_chunks, fake_reranker):
    results = search("encoder stack identical layers", top_k=3)
    assert results[0]["text"] == PAPERS["1111.11111"][1]
    assert results[0]["reranked"] is True
    assert results[0]["score"] == 4.0       # fake reranker: shared words
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_reranker_sees_only_the_top_candidates(library_with_chunks, fake_reranker, monkeypatch):
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 2)
    search("model dropout encoder retrieval attention", top_k=1)
    question, texts = fake_reranker.calls[-1]
    assert question == "model dropout encoder retrieval attention"
    assert len(texts) == 2


def test_rerank_can_be_turned_off(library_with_chunks, fake_reranker):
    results = search("encoder", rerank=False)
    assert fake_reranker.calls == []
    assert results[0]["reranked"] is False


def test_no_reranker_configured(library_with_chunks, no_reranker, fake_reranker):
    results = search("encoder")
    assert fake_reranker.calls == []
    assert not results[0]["reranked"]


def test_search_limited_to_papers(library_with_chunks):
    for mode in retriever.MODES:
        results = search("dropout attention retrieval encoder", top_k=10, mode=mode,
                         arxiv_ids=["2222.22222"])
        assert {r["arxiv_id"] for r in results} <= {"2222.22222"}


def test_search_unknown_paper(library_with_chunks):
    with pytest.raises(KeyError):
        search("anything", arxiv_ids=["9999.99999"])


def test_results_include_paper_and_pages(library_with_chunks):
    result = search("Pdrop dropout", top_k=1)[0]
    assert result["arxiv_id"] == "1111.11111"
    assert result["title"] == "Paper 1111.11111"
    assert (result["page_start"], result["page_end"]) == (1, 1)


def test_large_top_k_asks_each_method_for_more(library_with_chunks, monkeypatch, no_reranker):
    asked = []
    monkeypatch.setattr(config, "RETRIEVAL_CANDIDATES", 2)
    monkeypatch.setattr(vector_index, "dense_hits", lambda q, n, ids=None: asked.append(n) or [])
    search("anything at all", top_k=4)
    assert asked == [4]


def test_empty_library_returns_nothing(tmp_data_dir):
    database.create_database(quiet=True)
    retriever._bm25_index.__init__()
    assert search("anything") == []


@pytest.mark.parametrize("kwargs", [{"query": ""}, {"query": "  "}, {"query": "x", "mode": "magic"},
                                    {"query": "x", "top_k": -1}])
def test_invalid_arguments(library_with_chunks, kwargs):
    with pytest.raises(ValueError):
        search(**kwargs)


def test_bm25_index_finds_a_word_present_in_most_chunks(tmp_data_dir):
    # Most words are in most chunks (typical for one paper): rank-bm25's default
    # gives them negative weight, and its floor is negative too, so matches score below zero
    database.create_database(quiet=True)
    paper_id, _ = database.add_paper({"arxiv_id": "1111.11111", "title": "T"})
    texts = ["Attention model.", "Model attention.", "Dropout."]
    database.replace_chunks(paper_id, [Chunk(i, t, 1, 1) for i, t in enumerate(texts)])
    found = {chunk_id for chunk_id, _ in BM25Index().search("attention", top_n=5)}
    assert found == {chunk_id_of(texts[0]), chunk_id_of(texts[1])}


# ---------- spelling normalization ----------

def test_british_and_american_spellings_match():
    from app.retriever import index_terms
    assert index_terms("memorisation analysed behaviour") == index_terms("memorization analyzed behavior")


def test_normalization_leaves_names_numbers_and_short_words():
    from app.retriever import normalize_term
    for term in ["warmup_steps", "0.1", "pdrop", "fmem", "rise", "four", "retriever", "retrieval"]:
        assert normalize_term(term) == term


def test_bm25_finds_american_spelling_from_british_question(tmp_data_dir):
    database.create_database(quiet=True)
    paper_id, _ = database.add_paper({"arxiv_id": "3333.33333", "title": "P"})
    database.replace_chunks(paper_id, [Chunk(0, "we study memorization in diffusion models", 1, 1),
                                       Chunk(1, "unrelated text about cats", 1, 1)])
    hits = BM25Index().search("memorisation", top_n=5)
    assert [chunk_id for chunk_id, _ in hits] == [chunk_id_of("we study memorization in diffusion models")]


# ---------- several queries (extra_queries) ----------

@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_extra_queries_find_chunks_the_question_misses(library_with_chunks, mode):
    target = "The encoder is a stack of N = 6 identical layers."
    plain = search("Pdrop dropout", top_k=1, mode=mode, rerank=False)
    assert plain[0]["text"] != target
    both = search("Pdrop dropout", top_k=5, mode=mode, rerank=False,
                  extra_queries=["encoder stack identical layers"])
    assert target in [r["text"] for r in both]


def test_rerank_uses_best_score_over_all_queries(library_with_chunks, monkeypatch):
    dropout = "We used a dropout rate Pdrop = 0.1 for the base model."
    target = "The encoder is a stack of N = 6 identical layers."

    class ScriptedReranker:
        """The question likes the dropout chunk a bit; the extra query loves target."""
        def score(self, query, texts):
            import numpy as np
            wanted, value = ((dropout, 0.5) if query == "dropout question"
                             else (target, 0.9))
            return np.array([value if t == wanted else 0.0 for t in texts], dtype=np.float32)

    monkeypatch.setattr(retriever, "get_reranker", lambda: ScriptedReranker())
    alone = search("dropout question", top_k=1, extra_queries=None)
    assert alone[0]["text"] == dropout
    both = search("dropout question", top_k=2, extra_queries=["encoder layers"])
    assert [r["text"] for r in both] == [target, dropout]
    assert [r["score"] for r in both] == pytest.approx([0.9, 0.5])


def test_extra_queries_ranks_refer_to_the_original_question(library_with_chunks):
    results = search("Pdrop", top_k=5, mode="bm25", rerank=False,
                     extra_queries=["encoder stack identical layers"])
    by_text = {r["text"]: r for r in results}
    assert by_text["We used a dropout rate Pdrop = 0.1 for the base model."]["bm25_rank"] == 1
    assert by_text["The encoder is a stack of N = 6 identical layers."]["bm25_rank"] is None

    hybrid = search("Pdrop", top_k=5, rerank=False, extra_queries=["encoder stack identical layers"])
    plain = {x["chunk_id"]: x["dense_rank"] for x in search("Pdrop", top_k=5, rerank=False)}
    assert all(x["dense_rank"] == plain.get(x["chunk_id"]) for x in hybrid)


def test_extra_queries_ignores_blank_and_duplicate_queries(library_with_chunks, monkeypatch):
    seen = []
    real = retriever._bm25_index.search
    monkeypatch.setattr(retriever._bm25_index, "search",
                        lambda q, *a, **k: seen.append(q) or real(q, *a, **k))
    search("Pdrop", mode="bm25", rerank=False, extra_queries=["", "  ", "Pdrop", " other ", "other"])
    assert seen == ["Pdrop", "other"]


def test_no_extra_queries_matches_previous_behaviour(library_with_chunks):
    a = search("encoder layers", top_k=3, rerank=False)
    b = search("encoder layers", top_k=3, rerank=False, extra_queries=[])
    assert [r["chunk_id"] for r in a] == [r["chunk_id"] for r in b]



# ---------- spelling variant ----------

def test_spelling_variant():
    from app.retriever import spelling_variant
    assert spelling_variant("How is Memorisation analysed?") == "How is Memorization analyzed?"
    assert spelling_variant("memorization is fine") is None
    assert spelling_variant("warmup_steps and Pdrop") is None


def test_british_question_is_also_searched_in_american_spelling(library_with_chunks, monkeypatch):
    seen = []
    real = retriever._bm25_index.search
    monkeypatch.setattr(retriever._bm25_index, "search",
                        lambda q, *a, **k: seen.append(q) or real(q, *a, **k))
    search("the behaviour of dropout", mode="bm25", rerank=False)
    assert seen == ["the behaviour of dropout", "the behavior of dropout"]
    seen.clear()
    search("the behavior of dropout", mode="bm25", rerank=False)
    assert seen == ["the behavior of dropout"]                 # nothing extra for US spelling
