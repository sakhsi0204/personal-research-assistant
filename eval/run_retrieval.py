"""Retrieval benchmark: how often does a chunk containing the evidence reach the top k?

    python -m eval.run_retrieval                  # main comparison, both question sets
    python -m eval.run_retrieval --ablations      # + embedding model, chunk size, query prefix
    python -m eval.run_retrieval --rewrite        # + Gemini query rewriting (one request per question)
    python -m eval.run_retrieval --sets qasper    # one question set only

Runs on the benchmark library (data/benchmark/, built by `python -m
eval.import_qasper`), never on your own. Hand-written questions search the
whole library; QASPER questions search only their own paper (scope "paper"),
as QASPER intends. Ablations that re-chunk or switch models run on a
temporary copy of the benchmark library.
"""

import argparse
import json
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from app import config, database, library, retriever, vector_index
from app.reranker import get_reranker
from app.vector_manager import VectorManager
from eval.bench_library import reset_caches, use_benchmark_library
from eval.benchmark import (QUESTION_SETS, RESULTS_DIR, first_relevant_rank, is_relevant,
                            load_question_sets, retrieval_metrics)

DEPTH = 10            # rank list length used for every metric


# ---------- one ranked list per question ----------

def scope_ids(q):
    """arxiv_ids filter for a question: its paper for scope 'paper', else None (whole library)."""
    return [q["paper"]] if q.get("scope") == "paper" else None


def rank_tfidf(questions, chunks):
    """TF-IDF fitted on the chunks the question may search (the library, or its paper)."""
    paper_of = {p["id"]: p["arxiv_id"] for p in database.list_papers()}
    models = {}

    def model(scope):
        if scope not in models:
            subset = [c for c in chunks if scope is None or paper_of[c["paper_id"]] in scope]
            vm = VectorManager()
            vm.create_embeddings([c["text"] for c in subset])
            by_text = {}
            for c in subset:
                by_text.setdefault(c["text"], c["id"])
            models[scope] = (vm, by_text)
        return models[scope]

    out = {}
    for q in questions:
        scope = tuple(scope_ids(q)) if scope_ids(q) else None
        vm, by_text = model(scope)
        out[q["id"]] = [by_text[t] for t in vm.search(q["question"], top_k=DEPTH)]
    return out


def rank_search(questions, mode, rerank, extra=None):
    out, seconds = {}, []
    for q in questions:
        started = time.monotonic()
        results = retriever.search(q["question"], top_k=DEPTH, arxiv_ids=scope_ids(q), mode=mode,
                                   rerank=rerank, extra_queries=(extra or {}).get(q["id"]))
        seconds.append(time.monotonic() - started)
        out[q["id"]] = [r["chunk_id"] for r in results]
    return out, float(np.median(seconds))


def rank_wide_pool(questions, per_method=3):
    """Experimental: hybrid + reranker, but each method's own top few always reach the reranker."""
    reranker = get_reranker()
    out = {}
    for q in questions:
        allowed = None
        if scope_ids(q):
            allowed = database.chunk_ids_for_papers([database.get_paper(q["paper"])["id"]])
        dense = [c for c, _ in vector_index.dense_hits(q["question"], config.RETRIEVAL_CANDIDATES, allowed)]
        bm25 = [c for c, _ in retriever._bm25_index.search(q["question"], config.RETRIEVAL_CANDIDATES, allowed)]
        pool = [c for c, _ in retriever.reciprocal_rank_fusion([dense, bm25])][:config.RERANK_CANDIDATES]
        for c in dense[:per_method] + bm25[:per_method]:
            if c not in pool:
                pool.append(c)
        if not pool:
            out[q["id"]] = []
            continue
        chunks = database.get_chunks_by_ids(pool)
        scores = reranker.score(q["question"], [chunks[c]["text"] for c in pool])
        out[q["id"]] = [pool[i] for i in np.argsort(-scores, kind="stable")][:DEPTH]
    return out


def score(questions, ranking, texts):
    ranks = [first_relevant_rank([is_relevant(texts[c], q) for c in ranking[q["id"]]]) for q in questions]
    return retrieval_metrics(ranks), dict(zip([q["id"] for q in questions], ranks))


# ---------- temporary library copies for ablations ----------

@contextmanager
def temporary_library(embedding_model=None, chunk_size=None, query_prefix=None):
    """A copy of the current library re-chunked/re-embedded with other settings."""
    saved = {k: getattr(config, k) for k in ("DB_PATH", "INDEX_DIR", "EMBEDDING_MODEL", "EMBEDDING_QUERY_PREFIX")}
    saved_name = database.DB_NAME
    tmp = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    try:
        shutil.copy(saved["DB_PATH"], tmp / "eval.db")
        config.DB_PATH = database.DB_NAME = tmp / "eval.db"
        config.INDEX_DIR = tmp / "indexes"
        config.INDEX_DIR.mkdir()
        if embedding_model:
            config.EMBEDDING_MODEL = embedding_model
        if query_prefix is not None:
            config.EMBEDDING_QUERY_PREFIX = query_prefix
        reset_caches()
        if embedding_model or chunk_size:
            for paper in database.list_papers():
                overlap = int(chunk_size * config.AUTO_OVERLAP_RATIO) if chunk_size else None
                library.chunk_paper(paper["arxiv_id"], chunk_size=chunk_size, overlap=overlap)
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        database.DB_NAME = saved_name
        reset_caches()
        shutil.rmtree(tmp, ignore_errors=True)


def library_texts():
    chunks = database.all_chunks()
    return chunks, {c["id"]: c["text"] for c in chunks}


# ---------- experiments ----------

SETUPS = [("BM25", "bm25", False), ("Dense (bge-small + FAISS)", "dense", False),
          ("Hybrid (BM25 + dense, RRF)", "hybrid", False), ("Hybrid + reranker (default)", "hybrid", True)]
DEFAULT = "Hybrid + reranker (default)"


def main_comparison(questions, rewrite=False):
    """[(setup, metrics, ranks, median latency)] for one question set."""
    chunks, texts = library_texts()
    rows = [("TF-IDF (baseline)", *score(questions, rank_tfidf(questions, chunks), texts), None)]
    for name, mode, rerank in SETUPS:
        ranking, latency = rank_search(questions, mode, rerank)
        rows.append((name, *score(questions, ranking, texts), latency))
    rows.append(("Hybrid + reranker, wider pool (experiment)",
                 *score(questions, rank_wide_pool(questions), texts), None))
    if rewrite:
        from app import rag
        extra = {}
        for q in questions:
            extra[q["id"]] = rag.rewrite_queries(q["question"], scope_ids(q))
            time.sleep(2)
        ranking, latency = rank_search(questions, "hybrid", True, extra)
        rows.append(("Hybrid + reranker + --rewrite", *score(questions, ranking, texts), latency))
    return rows


ABLATIONS = [
    ("bge-small, auto chunks (445 tokens) [default]", {}),
    ("bge-small, no query prefix", {"query_prefix": ""}),
    ("all-MiniLM-L6-v2, auto chunks (254 tokens)", {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"}),
    ("bge-small, 128-token chunks", {"chunk_size": 128}),
    ("bge-small, 256-token chunks", {"chunk_size": 256}),
    ("bge-small, 384-token chunks", {"chunk_size": 384}),
]


def ablations(question_sets):
    """[(label, chunks, avg words, {set: (dense metrics, default metrics)})]."""
    rows = []
    for label, settings in ABLATIONS:
        with temporary_library(**settings):
            chunks, texts = library_texts()
            per_set = {}
            for name, questions in question_sets.items():
                dense, _ = rank_search(questions, "dense", False)
                full, _ = rank_search(questions, "hybrid", True)
                per_set[name] = (score(questions, dense, texts)[0], score(questions, full, texts)[0])
            rows.append((label, len(chunks), round(float(np.mean([len(c["text"].split()) for c in chunks]))), per_set))
        print(f"  done: {label}", flush=True)
    return rows


def groups(questions, ranks):
    """Metrics by question type (by answer type for QASPER)."""
    out = {}
    for q in questions:
        key = q.get("answer_type") or q["type"]
        out.setdefault(key, []).append(ranks[q["id"]])
    return {k: retrieval_metrics(v) for k, v in sorted(out.items())}


# ---------- printing ----------

def print_main(rows):
    print("| Retrieval setup | Hit@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Median latency |")
    print("|---|---|---|---|---|---|---|")
    for name, m, _, latency in rows:
        lat = f"{latency * 1000:.0f} ms" if latency is not None else "—"
        print(f"| {name} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | "
              f"{m['recall@10']:.2f} | {m['mrr@10']:.2f} | {lat} |")


def print_ablations(rows, names):
    head = " | ".join(f"{n} dense R@5 | {n} default R@5 | {n} default MRR" for n in names)
    print(f"\n| Setup | Chunks | Avg words | {head} |")
    print("|---" * (3 + 3 * len(names)) + "|")
    for label, n, words, per_set in rows:
        cells = " | ".join(f"{per_set[s][0]['recall@5']:.2f} | {per_set[s][1]['recall@5']:.2f} | "
                           f"{per_set[s][1]['mrr@10']:.2f}" for s in names)
        print(f"| {label} | {n} | {words} | {cells} |")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--sets", nargs="+", choices=sorted(QUESTION_SETS), default=sorted(QUESTION_SETS))
    args = parser.parse_args(argv)

    with use_benchmark_library():
        sets = {name: [q for q in qs if q["answerable"]] for name, qs in load_question_sets(args.sets).items()}
        n_papers, n_chunks = len(database.list_papers()), len(database.all_chunks())
        result = {"library": {"papers": n_papers, "chunks": n_chunks}, "sets": {}}
        for name, questions in sets.items():
            scope = "its own paper" if questions[0].get("scope") == "paper" else "the whole library"
            print(f"\n## {name}: {len(questions)} answerable questions, each searching {scope} "
                  f"({n_papers} papers, {n_chunks} chunks)\n", flush=True)
            rows = main_comparison(questions, rewrite=args.rewrite)
            print_main(rows)
            default_ranks = next(r[2] for r in rows if r[0] == DEFAULT)
            by_group = groups(questions, default_ranks)
            print("\nDefault setup by type: " + ", ".join(
                f"{k} R@5 {m['recall@5']:.2f} (n={m['n']})" for k, m in by_group.items()))
            missed = [q["id"] for q in questions if default_ranks[q["id"]] is None or default_ranks[q["id"]] > 5]
            print(f"Missed by the default (not in top 5): {len(missed)}")
            result["sets"][name] = {
                "questions": len(questions),
                "main": [{"setup": n, **m, "median_latency_s": lat, "ranks": r} for n, m, r, lat in rows],
                "by_type": by_group}
        if args.ablations:
            print("\nAblations (temporary copies of the benchmark library):", flush=True)
            abl = ablations(sets)
            print_ablations(abl, list(sets))
            result["ablations"] = [{"setup": l, "chunks": n, "avg_words": w,
                                    "sets": {s: {"dense": d, "default": f} for s, (d, f) in ps.items()}}
                                   for l, n, w, ps in abl]
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "retrieval.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"\nSaved {out.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
