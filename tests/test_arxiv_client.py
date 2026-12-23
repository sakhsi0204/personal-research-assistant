import pytest

from app.arxiv_client import (
    Paper,
    _to_paper,
    build_query,
    plain_query,
    get_paper,
    normalize_arxiv_id,
)
from tests.conftest import FakeClient, make_result


# ---------- normalize_arxiv_id ----------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1706.03762", "1706.03762"),
        ("1706.03762v7", "1706.03762"),
        ("  1706.03762  ", "1706.03762"),
        ("arXiv:1706.03762", "1706.03762"),
        ("2401.12345", "2401.12345"),
        ("0704.0001", "0704.0001"),
        ("1412.1234v2", "1412.1234"),
        ("https://arxiv.org/abs/1706.03762v7", "1706.03762"),
        ("https://arxiv.org/pdf/1706.03762v7.pdf", "1706.03762"),
        ("https://arxiv.org/pdf/1706.03762", "1706.03762"),
        ("http://arxiv.org/abs/1706.03762/", "1706.03762"),
        ("hep-th/9901001", "hep-th/9901001"),
        ("math.GT/0309136v2", "math.GT/0309136"),
        ("https://arxiv.org/abs/quant-ph/0201082v1", "quant-ph/0201082"),
    ],
)
def test_normalize_accepts_valid_ids(raw, expected):
    assert normalize_arxiv_id(raw) == expected


@pytest.mark.parametrize(
    "raw", ["", "   ", "hello", "1706.0376", "1412.12345", "17060.3762", "1706.03762v", "../1706.03762", None, 1706.03762]
)
def test_normalize_rejects_invalid_ids(raw):
    with pytest.raises(ValueError):
        normalize_arxiv_id(raw)


# ---------- build_query ----------

def test_build_query_requires_every_word():
    assert build_query("retrieval augmented generation") == (
        "all:retrieval AND all:augmented AND all:generation"
    )


def test_build_query_single_word():
    assert build_query("  transformers ") == "all:transformers"


@pytest.mark.parametrize(
    "advanced", ['ti:attention', 'au:vaswani AND ti:attention', '"attention is all you need"', "bert OR gpt"]
)
def test_build_query_passes_advanced_syntax_through(advanced):
    assert build_query(advanced) == advanced


TITLE = "Early Signatures of Memorization in Diffusion Models via Basin Geometry and Cyclic Denoising"


def test_build_query_drops_common_words():
    # This exact title returned 0 results from arXiv before common words were dropped
    assert build_query(TITLE) == (
        "all:Early AND all:Signatures AND all:Memorization AND all:Diffusion AND "
        "all:Models AND all:via AND all:Basin AND all:Geometry AND all:Cyclic AND all:Denoising"
    )


def test_build_query_strips_punctuation():
    assert build_query("BERT: Pre-training (of) transformers!") == (
        "all:BERT AND all:Pre AND all:training AND all:transformers"
    )


def test_build_query_title_with_colon_is_not_advanced_syntax():
    assert build_query("RAG: a survey").startswith("all:RAG AND")


def test_build_query_only_common_words_falls_back_to_plain_words():
    assert build_query("To be, or not to be?") == "To be or not to be"


def test_plain_query_removes_punctuation():
    assert plain_query("BERT: Pre-training!") == "BERT Pre training"


# ---------- _to_paper ----------

def test_to_paper_converts_all_fields():
    result = make_result(pdf_href="https://arxiv.org/pdf/1706.03762v7")
    assert _to_paper(result) == Paper(
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer"],
        abstract="The dominant sequence transduction models.",
        published="2017-06-12",
        pdf_url="https://arxiv.org/pdf/1706.03762v7",
        primary_category="cs.CL",
    )


def test_to_paper_builds_pdf_url_when_missing():
    paper = _to_paper(make_result(short_id="2401.12345v2", pdf_href=None))
    assert paper.pdf_url == "https://arxiv.org/pdf/2401.12345v2"


def test_to_paper_handles_old_style_ids():
    paper = _to_paper(make_result(short_id="hep-th/9901001v3"))
    assert paper.arxiv_id == "hep-th/9901001"


# ---------- search_arxiv: the papers it returns ----------

def test_search_returns_papers_in_order():
    client = FakeClient(search_results=[make_result("1111.11111v1", title="A"),
                                        make_result("2222.22222v1", title="B")])
    papers = search_arxiv("anything", client=client).papers
    assert [p.arxiv_id for p in papers] == ["1111.11111", "2222.22222"]


def test_search_sends_built_query_and_limit():
    client = FakeClient()
    search_arxiv("deep learning", max_results=7, client=client).papers
    search = client.searches[0]
    assert search.query == "all:deep AND all:learning"
    assert search.max_results == 7


def test_search_falls_back_to_plain_query_when_strict_finds_nothing():
    paper = make_result("2610.11670v1", title=TITLE)
    client = FakeClient(results_by_query={plain_query(TITLE): [paper]})

    papers = search_arxiv(TITLE, client=client).papers

    assert [p.arxiv_id for p in papers] == ["2610.11670"]
    assert [s.query for s in client.searches] == [build_query(TITLE), plain_query(TITLE)]


def test_search_does_not_fall_back_when_strict_finds_results():
    client = FakeClient(results_by_query={build_query("deep learning"): [make_result()]})
    search_arxiv("deep learning", client=client).papers
    assert len(client.searches) == 1


def test_search_advanced_syntax_never_falls_back():
    client = FakeClient(results_by_query={})
    assert search_arxiv('ti:"no such paper"', client=client).papers == []
    assert [s.query for s in client.searches] == ['ti:"no such paper"']


def test_search_no_results_returns_empty_list():
    assert search_arxiv("nothing", client=FakeClient()).papers == []


@pytest.mark.parametrize("query", ["", "   ", None])
def test_search_rejects_empty_query(query):
    client = FakeClient()
    with pytest.raises(ValueError):
        search_arxiv(query, client=client).papers
    assert client.searches == []


@pytest.mark.parametrize("max_results", [0, -5, 101])
def test_search_rejects_bad_max_results(max_results):
    with pytest.raises(ValueError):
        search_arxiv("ok", max_results=max_results, client=FakeClient()).papers


# ---------- get_paper ----------

def test_get_paper_found():
    client = FakeClient(results_by_id={"1706.03762": make_result()})
    paper = get_paper("https://arxiv.org/abs/1706.03762v7", client=client)
    assert paper.title == "Attention Is All You Need"
    assert client.searches[0].id_list == ["1706.03762"]


def test_get_paper_not_found_returns_none():
    assert get_paper("9999.99999", client=FakeClient()) is None


def test_get_paper_invalid_id_raises_without_calling_arxiv():
    client = FakeClient()
    with pytest.raises(ValueError):
        get_paper("not-an-id", client=client)
    assert client.searches == []


# ---------- exact titles and fallback flag ----------

from app.arxiv_client import is_exact_title, search_arxiv


@pytest.mark.parametrize("query, expected", [
    ("Attention Is All You Need", True),
    ("attention is all you need", True),
    ("  Attention is all you need!  ", True),
    ("Attention", False),
    ("Attention Is All You Need Now", False),
    ("", False),
])
def test_is_exact_title(query, expected):
    paper = _to_paper(make_result(title="Attention Is All\n You Need"))
    assert is_exact_title(paper, query) is expected


def test_exact_title_match_is_moved_first():
    client = FakeClient(search_results=[
        make_result("1111.11111v1", title="Attention Is All You Need for Graphs"),
        make_result("1706.03762v7", title="Attention Is All You Need"),
        make_result("2222.22222v1", title="Other"),
    ])
    papers = search_arxiv("attention is all you need", client=client).papers
    assert [p.arxiv_id for p in papers] == ["1706.03762", "1111.11111", "2222.22222"]


def test_search_arxiv_reports_strict_match():
    client = FakeClient(search_results=[make_result()])
    outcome = search_arxiv("attention", client=client)
    assert outcome.used_fallback is False
    assert len(outcome.papers) == 1


def test_search_arxiv_reports_fallback():
    client = FakeClient(results_by_query={plain_query(TITLE): [make_result("2610.11670v1", title=TITLE)]})
    assert search_arxiv(TITLE, client=client).used_fallback is True


def test_search_arxiv_no_results_at_all_is_still_marked_fallback():
    outcome = search_arxiv("nothing here", client=FakeClient(results_by_query={}))
    assert outcome.papers == []
    assert outcome.used_fallback is True
