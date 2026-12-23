"""The benchmark's own library in data/benchmark/, kept apart from your papers.

The benchmark needs a fixed set of papers (the 4 hand-written-question papers
plus the QASPER papers), so results don't change when you add or remove
papers from your own library, and your library isn't filled with benchmark
papers. `use_benchmark_library()` points every data path at it.
"""

from contextlib import contextmanager

from app import config, database, embeddings, retriever, vector_index

PATHS = ("DATA_DIR", "PDF_DIR", "TEXT_DIR", "INDEX_DIR", "DB_PATH")


def benchmark_dir():
    return config.PROJECT_ROOT / "data" / "benchmark"


def reset_caches():
    """Forget models and indexes loaded for another library or settings."""
    embeddings._embedder = None
    vector_index._indexes.clear()
    retriever._bm25_index = retriever.BM25Index()


def point_at(data_dir):
    config.DATA_DIR = data_dir
    config.PDF_DIR = data_dir / "pdfs"
    config.TEXT_DIR = data_dir / "text"
    config.INDEX_DIR = data_dir / "indexes"
    config.DB_PATH = database.DB_NAME = data_dir / "benchmark.db"
    reset_caches()


@contextmanager
def use_benchmark_library(must_exist=True):
    """Run the body against data/benchmark/; restores the previous paths after."""
    saved = {name: getattr(config, name) for name in PATHS}
    saved_db = database.DB_NAME
    target = benchmark_dir()
    if must_exist and not (target / "benchmark.db").exists():
        raise FileNotFoundError("The benchmark library isn't built yet. Run: python -m eval.import_qasper")
    try:
        point_at(target)
        yield target
    finally:
        for name, value in saved.items():
            setattr(config, name, value)
        database.DB_NAME = saved_db
        reset_caches()
