import pytest

from app.vector_manager import VectorManager

CHUNKS = [
    "Transformers are deep learning models used in NLP.",
    "Attention mechanism helps models focus on important words.",
    "BERT is a transformer-based language model.",
    "GPT generates human-like text.",
    "Deep learning uses neural networks.",
]


@pytest.fixture
def index():
    vm = VectorManager()
    vm.create_embeddings(CHUNKS)
    return vm


def test_best_match_comes_first(index):
    assert index.search("What are transformers?")[0] == CHUNKS[0]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("attention mechanism", CHUNKS[1]),
        ("BERT language model", CHUNKS[2]),
        ("GPT text generation", CHUNKS[3]),
        ("neural networks", CHUNKS[4]),
    ],
)
def test_keyword_queries_find_the_right_chunk(index, query, expected):
    assert index.search(query, top_k=1) == [expected]


def test_returns_top_k_results(index):
    assert len(index.search("deep learning", top_k=2)) == 2


def test_top_k_larger_than_corpus_returns_everything(index):
    results = index.search("deep learning", top_k=100)
    assert sorted(results) == sorted(CHUNKS)


def test_results_are_unique_and_from_the_corpus(index):
    results = index.search("transformer models", top_k=5)
    assert len(set(results)) == len(results)
    assert all(r in CHUNKS for r in results)


def test_query_with_no_matching_words_still_returns_results(index):
    # No overlap means all scores are 0; ties keep the original order
    assert index.search("zzzz qqqq", top_k=2) == CHUNKS[:2]


def test_search_before_indexing_raises():
    with pytest.raises(RuntimeError):
        VectorManager().search("anything")


def test_empty_chunks_raise():
    with pytest.raises(ValueError):
        VectorManager().create_embeddings([])


def test_non_string_chunks_raise():
    with pytest.raises(TypeError):
        VectorManager().create_embeddings(["ok", 42])


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_raises(index, top_k):
    with pytest.raises(ValueError):
        index.search("deep learning", top_k=top_k)


def test_reindexing_replaces_old_chunks(index):
    index.create_embeddings(["completely new text about cats"])
    assert index.search("cats") == ["completely new text about cats"]
