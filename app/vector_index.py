"""Dense (meaning-based) search over chunk embeddings with FAISS.

The database is the source of truth for embeddings. The FAISS index is
a cache built from it and saved to data/indexes/; a fingerprint of which
chunks it holds is saved alongside, and the index is rebuilt whenever
the library has changed since it was saved.
"""

import json
import re

import faiss
import numpy as np

from app import config, database
from app.embeddings import get_embedder


def _slug(model_name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)


class VectorIndex:

    def __init__(self, model_name):
        self.model_name = model_name
        self.index = None
        self.fingerprint = None

    @property
    def index_path(self):
        return config.INDEX_DIR / f"{_slug(self.model_name)}.faiss"

    @property
    def meta_path(self):
        return config.INDEX_DIR / f"{_slug(self.model_name)}.json"

    def _saved_fingerprint(self):
        try:
            return json.loads(self.meta_path.read_text())["fingerprint"]
        except (FileNotFoundError, KeyError, ValueError):
            return None

    def load(self):
        """Load the saved index if it matches the database, else rebuild it.

        Returns "memory", "disk" or "rebuilt" to say where it came from.
        """
        current = database.embeddings_fingerprint(self.model_name)

        if self.index is not None and self.fingerprint == current:
            return "memory"

        if self.index_path.exists() and self._saved_fingerprint() == current:
            self.index = faiss.read_index(str(self.index_path))
            self.fingerprint = current
            return "disk"

        self.rebuild(current)
        return "rebuilt"

    def rebuild(self, fingerprint=None):
        """Build the index from the database and save it to disk."""
        ids, vectors = database.load_embeddings(self.model_name)

        if len(ids):
            index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
            index.add_with_ids(vectors, ids)
        else:
            index = None

        self.index = index
        self.fingerprint = fingerprint or database.embeddings_fingerprint(self.model_name)

        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        if index is None:
            self.index_path.unlink(missing_ok=True)
        else:
            faiss.write_index(index, str(self.index_path))
        self.meta_path.write_text(json.dumps({
            "model": self.model_name,
            "fingerprint": self.fingerprint,
            "count": int(len(ids)),
        }))

    def search(self, query_vector, top_k, chunk_ids=None):
        """Return [(chunk_id, score)], best first. Scores are cosine similarity.

        chunk_ids, if given, limits the search to those chunks.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        self.load()
        if self.index is None:
            return []

        params = None
        if chunk_ids is not None:
            if len(chunk_ids) == 0:
                return []
            selector = faiss.IDSelectorBatch(np.asarray(chunk_ids, dtype=np.int64))
            params = faiss.SearchParameters(sel=selector)

        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, ids = self.index.search(query, top_k, params=params)

        return [(int(i), float(score)) for i, score in zip(ids[0], scores[0]) if i != -1]


_indexes = {}


def get_index(model_name=None):
    """The shared VectorIndex for a model (default: the configured one)."""
    model_name = model_name or get_embedder().model_name
    if model_name not in _indexes:
        _indexes[model_name] = VectorIndex(model_name)
    return _indexes[model_name]


def dense_hits(query, top_n, chunk_ids=None):
    """[(chunk_id, cosine score)] for the query, best first."""
    embedder = get_embedder()
    query_vector = embedder.encode_query(query)
    return get_index(embedder.model_name).search(query_vector, top_n, chunk_ids=chunk_ids)


def dense_search(query, top_k=None, arxiv_ids=None):
    """Find the chunks closest in meaning to the query.

    Returns dicts with chunk_id, score, text, page_start, page_end,
    arxiv_id and title, best first. arxiv_ids limits the search to
    those papers; a paper that isn't saved raises KeyError.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")

    top_k = top_k or config.TOP_K

    chunk_ids = None
    if arxiv_ids:
        paper_ids = []
        for arxiv_id in arxiv_ids:
            paper = database.get_paper(arxiv_id)
            if paper is None:
                raise KeyError(f"{arxiv_id} is not in your library")
            paper_ids.append(paper["id"])
        chunk_ids = database.chunk_ids_for_papers(paper_ids)

    hits = dense_hits(query, top_k, chunk_ids)

    chunks = database.get_chunks_by_ids([chunk_id for chunk_id, _ in hits])
    results = []
    for chunk_id, score in hits:
        chunk = chunks.get(chunk_id)
        if chunk is None:        # removed since the index was loaded
            continue
        results.append({
            "chunk_id": chunk_id,
            "score": score,
            "text": chunk["text"],
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "arxiv_id": chunk["arxiv_id"],
            "title": chunk["title"],
        })
    return results
