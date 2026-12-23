"""Hybrid retrieval: keyword (BM25) + meaning (dense), fused, then reranked.

    question ──► BM25 top N ──┐
             └─► dense top N ─┴─► Reciprocal Rank Fusion ─► reranker on top M ─► top k

- BM25 finds exact terms (names, symbols, numbers like "N = 6") that
  embeddings blur; dense search finds paraphrases BM25 misses.
- RRF merges the two ranked lists using only ranks, so their very
  different score scales don't matter.
- The cross-encoder reranker reads question and chunk together, which is
  more accurate but too slow to run on every chunk.
"""

import math
import re

import numpy as np
from rank_bm25 import BM25Okapi

from app import config, database, vector_index
from app.arxiv_client import STOPWORDS
from app.reranker import get_reranker

MODES = ("hybrid", "dense", "bm25")

_TOKEN = re.compile(r"[a-z0-9]+(?:[_.\-][a-z0-9]+)*")
_PARTS = re.compile(r"[_.\-]")


def tokenize(text):
    """Lower-cased search terms for BM25.

    Joined terms are kept whole and also split, so "warmup_steps" and
    "dot-product" match both the exact term and its parts. Common words
    (STOPWORDS) are dropped.
    """
    terms = []
    for token in _TOKEN.findall(text.lower()):
        pieces = [token]
        if _PARTS.search(token):
            pieces += [part for part in _PARTS.split(token) if part]
        terms += [piece for piece in pieces if piece not in STOPWORDS]
    return terms


# British -> American endings, so "memorisation" and "memorization" match.
# Applied to chunks and questions alike, so an odd mapping can't cause a mismatch.
_BRITISH = [(re.compile(r"is(ation|ations|e|ed|es|ing|er|ers)$"), r"iz\1"),
            (re.compile(r"ys(e|ed|es|ing)$"), r"yz\1"),
            (re.compile(r"our(s|ed|ing|ite|ites|al)?$"), r"or\1")]
_normal_cache = {}


def normalize_term(term):
    """US spelling for plain words, so "memorisation" finds "memorization".

    Numbers and joined terms ("warmup_steps", "0.1") are kept exactly.
    Full stemming was tried and measured worse: it merges words that mean
    different things in papers (retriever/retrieval, encoder/encoding).
    """
    cached = _normal_cache.get(term)
    if cached is None:
        cached = term
        if term.isalpha() and len(term) > 5:
            for pattern, replacement in _BRITISH:
                cached = pattern.sub(replacement, cached)
        _normal_cache[term] = cached
    return cached


def spelling_variant(text):
    """The text with British spellings made American, or None if nothing changed.

    BM25 already matches both spellings; the embedding model and reranker
    don't quite, so a question with "memorisation" is also searched as
    "memorization" (it measured rank 6 -> 4 for the answer passage).
    """
    def americanize(match):
        word = match.group(0)
        normal = normalize_term(word.lower())
        if normal == word.lower():
            return word
        return normal.capitalize() if word[0].isupper() else normal

    variant = re.sub(r"[A-Za-z]+", americanize, text)
    return variant if variant != text else None


def index_terms(text):
    """The terms BM25 indexes and searches for: tokenize, then normalize_term."""
    return [normalize_term(term) for term in tokenize(text)]


class LuceneBM25(BM25Okapi):
    """BM25 with Lucene's term weight (idf), which is always positive.

    rank-bm25's default gives terms found in more than half the chunks a
    negative weight, so a chunk containing a common but relevant word
    (like "attention" in a library of transformer papers) would score
    below chunks that don't contain it.
    """

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


class BM25Index:
    """BM25 over every chunk in the library, rebuilt when chunks change."""

    def __init__(self):
        self.fingerprint = None
        self.chunk_ids = []
        self.bm25 = None

    def load(self):
        current = database.chunks_fingerprint()
        if current == self.fingerprint:
            return "memory"

        chunks = database.all_chunks()
        self.chunk_ids = [chunk["id"] for chunk in chunks]
        corpus = [index_terms(chunk["text"]) for chunk in chunks]
        # BM25Okapi can't be built from zero documents
        self.bm25 = LuceneBM25(corpus) if corpus else None
        self.fingerprint = current
        return "rebuilt"

    def search(self, query, top_n, chunk_ids=None):
        """Return [(chunk_id, score)], best first; only chunks sharing a term."""
        self.load()
        terms = index_terms(query)
        if self.bm25 is None or not terms:
            return []

        scores = self.bm25.get_scores(terms)
        allowed = None if chunk_ids is None else set(chunk_ids)
        hits = [(chunk_id, float(score))
                for chunk_id, score in zip(self.chunk_ids, scores)
                if score > 0 and (allowed is None or chunk_id in allowed)]
        hits.sort(key=lambda hit: -hit[1])
        return hits[:top_n]


_bm25_index = BM25Index()


def reciprocal_rank_fusion(rankings, k=None):
    """Merge ranked lists of ids: score(id) = sum of 1 / (k + rank).

    Ranks start at 1. Ties keep the order in which ids were first seen.
    Returns [(id, fused_score)], best first.
    """
    k = config.RRF_K if k is None else k
    scores, first_seen = {}, {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores.items(), key=lambda pair: (-pair[1], first_seen[pair[0]]))


def chunk_ids_for(arxiv_ids):
    """Chunk ids of the given papers; None means every chunk."""
    if not arxiv_ids:
        return None
    paper_ids = []
    for arxiv_id in arxiv_ids:
        paper = database.get_paper(arxiv_id)
        if paper is None:
            raise KeyError(f"{arxiv_id} is not in your library")
        paper_ids.append(paper["id"])
    return database.chunk_ids_for_papers(paper_ids)


def search(query, top_k=None, arxiv_ids=None, mode="hybrid", rerank=True, extra_queries=None):
    """Find the chunks that best answer the question.

    mode: "hybrid" (BM25 + dense, fused), "dense" or "bm25".
    rerank: re-score the best candidates with the reranker (if one is set).
    arxiv_ids limits the search to those papers; an unsaved paper raises KeyError.
    extra_queries: other wordings of the question (e.g. from rag.rewrite_queries).
    A question with British spellings is also searched in American spelling.
    Every query is searched, all the lists are fused, and the reranker gives
    each chunk its best score over all queries, so a chunk that matches one
    good wording isn't buried by a misleading word in another.

    Returns dicts with chunk_id, score, dense_rank, bm25_rank, reranked,
    text, page_start, page_end, arxiv_id and title, best first. `score` is
    the reranker's score if reranked, otherwise the fused/dense/BM25 score.
    Ranks are 1-based positions in each method's list for the original
    query (None if not found there).
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")

    top_k = top_k or config.TOP_K
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    queries = [query]
    variant = spelling_variant(query)
    for extra in ([variant] if variant else []) + list(extra_queries or []):
        if extra and extra.strip() and extra.strip() not in queries:
            queries.append(extra.strip())

    chunk_ids = chunk_ids_for(arxiv_ids)
    candidates_per_method = max(config.RETRIEVAL_CANDIDATES, top_k)

    lists = []          # [(dense_hits, bm25_hits)] per query
    for q in queries:
        dense_hits, bm25_hits = [], []
        if mode in ("hybrid", "dense"):
            dense_hits = vector_index.dense_hits(q, candidates_per_method, chunk_ids)
        if mode in ("hybrid", "bm25"):
            bm25_hits = _bm25_index.search(q, candidates_per_method, chunk_ids)
        lists.append((dense_hits, bm25_hits))

    dense_rank = {chunk_id: rank for rank, (chunk_id, _) in enumerate(lists[0][0], start=1)}
    bm25_rank = {chunk_id: rank for rank, (chunk_id, _) in enumerate(lists[0][1], start=1)}

    if mode == "hybrid" or len(queries) > 1:
        ranked = reciprocal_rank_fusion(
            [[i for i, _ in hits] for pair in lists for hits in pair if hits])
    else:
        ranked = lists[0][0] or lists[0][1]

    reranker = get_reranker() if rerank else None
    if reranker is not None:
        ranked = ranked[:max(config.RERANK_CANDIDATES, top_k)]

    chunks = database.get_chunks_by_ids([chunk_id for chunk_id, _ in ranked])
    ranked = [(chunk_id, score) for chunk_id, score in ranked if chunk_id in chunks]

    if reranker is not None and ranked:
        texts = [chunks[chunk_id]["text"] for chunk_id, _ in ranked]
        scores = reranker.score(queries[0], texts)
        for q in queries[1:]:
            scores = np.maximum(scores, reranker.score(q, texts))
        order = sorted(range(len(ranked)), key=lambda i: -scores[i])   # stable for ties
        ranked = [(ranked[i][0], float(scores[i])) for i in order]

    results = []
    for chunk_id, score in ranked[:top_k]:
        chunk = chunks[chunk_id]
        results.append({
            "chunk_id": chunk_id,
            "score": score,
            "dense_rank": dense_rank.get(chunk_id),
            "bm25_rank": bm25_rank.get(chunk_id),
            "reranked": reranker is not None,
            "text": chunk["text"],
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "arxiv_id": chunk["arxiv_id"],
            "title": chunk["title"],
        })
    return results
