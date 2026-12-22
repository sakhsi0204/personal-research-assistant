"""Search arXiv and fetch paper metadata."""

import re
from dataclasses import asdict, dataclass

import arxiv

# Current IDs (2007+): 0704.0001 (until 2014) or 1706.03762v7 (2015+)
_NEW_ID = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
# Old IDs (before 2007): hep-th/9901001 or math.GT/0309136v2
_OLD_ID = re.compile(r"^[a-z\-]+(\.[A-Z]{2})?/\d{7}(v\d+)?$")
_VERSION = re.compile(r"v\d+$")
# arXiv field prefixes (ti:, au:, ...), quoted phrases or boolean operators
_ADVANCED_SYNTAX = re.compile(r'\b(ti|au|abs|co|jr|cat|rn|id|all):|"|\b(AND|OR|ANDNOT)\b')
_WORD = re.compile(r"[A-Za-z0-9]+")

# Common words that make arXiv's "all words must match" queries return
# nothing (e.g. "...Memorization in Diffusion Models via..." found 0 papers)
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)

MAX_RESULTS_LIMIT = 100

_client = None


@dataclass
class Paper:
    arxiv_id: str           # without version, e.g. "1706.03762"
    title: str
    authors: list
    abstract: str
    published: str          # YYYY-MM-DD
    pdf_url: str
    primary_category: str = ""

    def to_dict(self):
        return asdict(self)


def normalize_arxiv_id(raw):
    """Turn an ID or arXiv URL into a bare ID without version.

    Accepts "1706.03762", "1706.03762v7", "arXiv:1706.03762",
    "https://arxiv.org/abs/1706.03762v7" and ".../pdf/1706.03762v7.pdf".
    Raises ValueError for anything that isn't a valid arXiv ID.
    """
    if not isinstance(raw, str):
        raise ValueError(f"not a valid arXiv ID: {raw!r}")

    value = raw.strip()

    for marker in ("arxiv.org/abs/", "arxiv.org/pdf/"):
        if marker in value:
            value = value.split(marker, 1)[1]

    value = value.split("?")[0].split("#")[0].rstrip("/")
    value = value.removesuffix(".pdf")

    if value.lower().startswith("arxiv:"):
        value = value[len("arxiv:"):]

    if not (_NEW_ID.match(value) or _OLD_ID.match(value)):
        raise ValueError(f"not a valid arXiv ID: {raw!r}")

    if _NEW_ID.match(value):
        # Up to 1412 the number after the dot has 4 digits; from 1501 it has 5
        yymm, number = value.split(".")
        expected_digits = 5 if int(yymm) >= 1501 else 4
        if len(_VERSION.sub("", number)) != expected_digits:
            raise ValueError(f"not a valid arXiv ID: {raw!r}")

    return _VERSION.sub("", value)


def build_query(text):
    """Turn plain words into an arXiv query that requires all of them.

    Punctuation and common words (STOPWORDS) are dropped. Text already
    using arXiv syntax (field prefixes like ti:, quotes, AND/OR) is
    passed through unchanged.
    """
    text = text.strip()

    if _ADVANCED_SYNTAX.search(text):
        return text

    words = [word for word in _WORD.findall(text) if word.lower() not in STOPWORDS]

    if not words:
        return plain_query(text)

    return " AND ".join(f"all:{word}" for word in words)


def plain_query(text):
    """The words of the text with punctuation removed, for arXiv's default
    relevance search (no word is required)."""
    return " ".join(_WORD.findall(text))


def _to_paper(result):
    """Convert an arxiv.Result into a Paper."""
    short_id = result.get_short_id()

    return Paper(
        arxiv_id=_VERSION.sub("", short_id),
        title=" ".join(result.title.split()),
        authors=[author.name for author in result.authors],
        abstract=" ".join(result.summary.split()),
        published=result.published.date().isoformat(),
        pdf_url=result.pdf_url or f"https://arxiv.org/pdf/{short_id}",
        primary_category=result.primary_category,
    )


def _get_client():
    global _client
    if _client is None:
        _client = arxiv.Client()
    return _client


@dataclass
class SearchOutcome:
    papers: list
    used_fallback: bool = False   # True if the strict query found nothing


def is_exact_title(paper, query):
    """True if the query is the paper's title (ignoring case and punctuation)."""
    def words(text):
        return [word.lower() for word in _WORD.findall(text)]
    return bool(words(query)) and words(paper.title) == words(query)


def search_papers(query, max_results=10, client=None):
    """Search arXiv and return a list of Paper, most relevant first."""
    return search_arxiv(query, max_results=max_results, client=client).papers


def search_arxiv(query, max_results=10, client=None):
    """Search arXiv and return a SearchOutcome.

    First requires every (non-common) word to match; if that finds
    nothing, retries as a plain relevance search. Queries written in
    arXiv syntax are sent once, as written. A paper whose title is
    exactly the query is moved to the front.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")

    if not 1 <= max_results <= MAX_RESULTS_LIMIT:
        raise ValueError(f"max_results must be between 1 and {MAX_RESULTS_LIMIT}")

    client = client or _get_client()
    built = build_query(query)

    results = list(client.results(arxiv.Search(query=built, max_results=max_results)))

    # Requiring every word can miss real papers; fall back to plain relevance
    # search (but respect queries the user wrote in arXiv syntax)
    fallback = plain_query(query)
    is_advanced = _ADVANCED_SYNTAX.search(query) is not None
    used_fallback = False
    if not results and not is_advanced and fallback and fallback != built:
        results = list(client.results(arxiv.Search(query=fallback, max_results=max_results)))
        used_fallback = True

    papers = [_to_paper(result) for result in results]

    # Exact title matches first; otherwise keep arXiv's relevance order
    papers.sort(key=lambda paper: not is_exact_title(paper, query))

    return SearchOutcome(papers=papers, used_fallback=used_fallback)


def get_paper(arxiv_id, client=None):
    """Fetch one paper by ID. Returns None if arXiv has no such paper."""
    arxiv_id = normalize_arxiv_id(arxiv_id)

    search = arxiv.Search(id_list=[arxiv_id], max_results=1)
    results = list((client or _get_client()).results(search))

    return _to_paper(results[0]) if results else None
