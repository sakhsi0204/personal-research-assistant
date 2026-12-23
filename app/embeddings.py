"""Turn text into vectors with a sentence-transformers model.

The model is loaded once, on first use. Its tokenizer is also used to
measure chunk sizes, so chunks never exceed what the model can read.
"""

import os

import numpy as np

from app import config

# Keep model loading quiet (progress bars and long-input warnings)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

_embedder = None


def load_model(model_class, name):
    """Load a Hugging Face model, from the local cache if it's there.

    Loading normally checks huggingface.co for updates every time, which
    measured ~11 s slower and can hang when the network is bad. Only a
    model that isn't downloaded yet is fetched online.
    """
    try:
        return model_class(name, local_files_only=True)
    except OSError:                      # not in the cache yet
        return model_class(name)

# Prefixes the model authors recommend for search queries (chunks get none)
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder:

    def __init__(self, model_name=None, query_prefix=None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        if query_prefix is None:
            query_prefix = config.EMBEDDING_QUERY_PREFIX
        if query_prefix is None:
            query_prefix = QUERY_PREFIXES.get(self.model_name, "")
        self.query_prefix = query_prefix
        self._model = None
        self._token_cache = {}

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = load_model(SentenceTransformer, self.model_name)
        return self._model

    @property
    def dimension(self):
        return self.model.get_sentence_embedding_dimension()

    @property
    def max_tokens(self):
        """Tokens of text the model reads; the 2 special tokens it adds are excluded."""
        return self.model.max_seq_length - 2

    def count_tokens(self, word):
        """How many tokens the model's tokenizer splits one word into."""
        count = self._token_cache.get(word)
        if count is None:
            count = len(self.model.tokenizer.tokenize(word))
            self._token_cache[word] = count
        return count

    def count_text_tokens(self, text):
        """Tokens in a whole text (without the model's special tokens)."""
        return sum(self.count_tokens(word) for word in text.split())

    def encode_query(self, query):
        """Vector for a search query, with the model's query prefix."""
        return self.encode([self.query_prefix + query])[0]

    def encode(self, texts, batch_size=32):
        """Return an (n, dimension) float32 array of unit-length vectors."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


def get_embedder():
    """The shared Embedder (the model loads on first use)."""
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
