"""Re-score candidate chunks with a cross-encoder.

A cross-encoder reads the question and a chunk together and scores how
well the chunk answers it. That's slower than comparing vectors, so it
only re-scores the few best candidates from first-stage retrieval.
"""

import os

import numpy as np

from app import config
from app.embeddings import load_model

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# [CLS] question [SEP] chunk [SEP]
PAIR_SPECIAL_TOKENS = 3

_reranker = None


class Reranker:

    def __init__(self, model_name=None):
        self.model_name = model_name or config.RERANKER_MODEL
        self._model = None
        self._token_cache = {}

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = load_model(CrossEncoder, self.model_name)
        return self._model

    @property
    def max_tokens(self):
        """Tokens the model reads for question + chunk together, special tokens included."""
        return self.model.max_length

    @property
    def max_chunk_tokens(self):
        """Largest chunk that always fits next to a question of RERANK_QUERY_TOKENS."""
        return self.max_tokens - PAIR_SPECIAL_TOKENS - config.RERANK_QUERY_TOKENS

    def count_tokens(self, word):
        count = self._token_cache.get(word)
        if count is None:
            count = len(self.model.tokenizer.tokenize(word))
            self._token_cache[word] = count
        return count

    def trim_query(self, query):
        """Cut the question to RERANK_QUERY_TOKENS so it never pushes chunk text out."""
        kept, used = [], 0
        for word in query.split():
            used += self.count_tokens(word)
            if used > config.RERANK_QUERY_TOKENS:
                break
            kept.append(word)
        return " ".join(kept)

    def score(self, query, texts):
        """One relevance score per text (higher is better)."""
        texts = list(texts)
        if not texts:
            return np.zeros(0, dtype=np.float32)
        query = self.trim_query(query)
        scores = self.model.predict([(query, text) for text in texts], show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)


def get_reranker():
    """The shared Reranker, or None if RERANKER_MODEL is empty (reranking off)."""
    global _reranker
    if not config.RERANKER_MODEL:
        return None
    if _reranker is None or _reranker.model_name != config.RERANKER_MODEL:
        _reranker = Reranker()
    return _reranker
