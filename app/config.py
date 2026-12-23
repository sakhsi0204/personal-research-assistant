"""Project settings: file paths and values loaded from .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

# Paths (everything under data/ is gitignored)
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
TEXT_DIR = DATA_DIR / "text"
INDEX_DIR = DATA_DIR / "indexes"
DB_PATH = DATA_DIR / "research_papers.db"

# Gemini. Model names change over time: `python -m app.main models` lists
# the ones your key can use. Empty GEMINI_MODEL uses the default below.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
# Optional: "low" / "high" for models with a thinking step; empty = model default
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "").strip()
# Thinking for answers in `ask`. With none, flash-lite refused questions that
# need one step of inference (e.g. "earlier than fmem" -> the paper's early
# signal); "low" fixed that for ~2 s more per answer. Empty = GEMINI_THINKING_LEVEL.
ANSWER_THINKING_LEVEL = os.getenv("ANSWER_THINKING_LEVEL", "low").strip()
# Seconds to wait for one Gemini response before giving up on it (then retried
# like a network error). Without a limit a stalled connection hangs forever.
GEMINI_TIMEOUT = float(os.getenv("GEMINI_TIMEOUT", "120"))

# Questions over several papers (`ask --papers A B ...`): each paper is searched
# on its own and contributes this many passages, so no paper is crowded out.
PASSAGES_PER_PAPER = int(os.getenv("PASSAGES_PER_PAPER", "4"))
MAX_COMPARE_PAPERS = int(os.getenv("MAX_COMPARE_PAPERS", "8"))


def _int_or_auto(name, default="auto"):
    """Read a whole-number setting; "auto" (or empty) gives None."""
    value = os.getenv(name, default).strip().lower()
    if value in ("", "auto"):
        return None
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be a whole number or 'auto', got {value!r}") from None


# Retrieval
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Text put in front of search queries (not chunks). None = the model's
# recommended prefix if it has one (see embeddings.QUERY_PREFIXES).
EMBEDDING_QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX")

# Chunk sizes are in tokens of the embedding model's own tokenizer.
# None ("auto") = as much as the model reads, up to AUTO_CHUNK_CEILING;
# overlap "auto" = AUTO_OVERLAP_RATIO of the chunk size.
CHUNK_SIZE = _int_or_auto("CHUNK_SIZE")
CHUNK_OVERLAP = _int_or_auto("CHUNK_OVERLAP")
AUTO_CHUNK_CEILING = 512      # never larger, even for long-context models
AUTO_OVERLAP_RATIO = 0.2

TOP_K = int(os.getenv("TOP_K", "5"))

# Hybrid retrieval: each method proposes RETRIEVAL_CANDIDATES chunks, the
# lists are merged with Reciprocal Rank Fusion (RRF_K), and the best
# RERANK_CANDIDATES are re-scored by the reranker.
RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "30"))
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))
RRF_K = int(os.getenv("RRF_K", "60"))
# Tokens reserved for the question when the reranker reads question + chunk
# together; chunks are sized to fit in what remains.
RERANK_QUERY_TOKENS = int(os.getenv("RERANK_QUERY_TOKENS", "64"))


def ensure_dirs():
    """Create the data folders if they don't exist yet."""
    for folder in (DATA_DIR, PDF_DIR, TEXT_DIR, INDEX_DIR):
        folder.mkdir(parents=True, exist_ok=True)
