"""Benchmark helpers: questions, evidence matching and metrics.

A question's evidence is one or more quotes from the paper, with their
page. A retrieved chunk counts as relevant when it contains one of those
quotes. Matching ignores case, spacing, punctuation, ligatures and
line-break hyphens, and also accepts
  - most (70%) of a quote as one run of words (a quote cut by a chunk boundary), or
  - most (60%) of the quote's 4-word sequences (QASPER's evidence text has
    citations replaced by BIBREF placeholders, so the PDF's "[12]" or
    "(Smith et al., 2019)" interrupts an exact match).
"""

import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
QASPER_PATH = EVAL_DIR / "qasper.jsonl"
QUESTION_SETS = {"handwritten": QUESTIONS_PATH, "qasper": QASPER_PATH}
RESULTS_DIR = EVAL_DIR / "results"

TYPES = {"detail", "method", "result", "paraphrase", "limitation", "qasper", "unanswerable"}
SCOPES = {"library", "paper"}     # search the whole library, or only the question's paper
PARTIAL_MATCH = 0.7
SHINGLE = 4
SHINGLE_MATCH = 0.6
_PLACEHOLDER = re.compile(r"\b(?:BIBREF|TABREF|FIGREF|SECREF|INLINEFORM|DISPLAYFORM)\d+\b|FLOAT SELECTED:")


def normalize(text):
    """Lower-case letters and digits only: "train-\\ning, N = 6" -> "trainingn6"."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text or "").lower())


def words(text):
    """Normalized words, QASPER placeholders dropped."""
    out = (normalize(w) for w in _PLACEHOLDER.sub(" ", text or "").split())
    return [w for w in out if w]


def shingles(word_list, size=SHINGLE):
    return {" ".join(word_list[i:i + size]) for i in range(len(word_list) - size + 1)}


@lru_cache(maxsize=8192)
def _text_shingles(text):
    return shingles(words(text))


def shingle_coverage(quote, text):
    """Share of the quote's 4-word sequences that appear in the text (0 for short quotes)."""
    wanted = shingles(words(quote))
    if not wanted:
        return 0.0
    return len(wanted & _text_shingles(text)) / len(wanted)


def quote_in_text(quote, text, partial=PARTIAL_MATCH):
    """True if text contains the quote, or (partial) enough of it (see module notes)."""
    target = normalize(text)
    quote_words = words(quote)
    if "".join(quote_words) and "".join(quote_words) in target:
        return True
    if not partial:
        return False
    size = math.ceil(partial * len(quote_words))
    if size < 4:                       # too short to match partially with confidence
        return False
    if any("".join(quote_words[i:i + size]) in target for i in range(len(quote_words) - size + 1)):
        return True
    return shingle_coverage(quote, text) >= SHINGLE_MATCH


def is_relevant(chunk_text, question):
    return any(quote_in_text(e["quote"], chunk_text) for e in question["evidence"])


def load_question_sets(names=("handwritten", "qasper")):
    """{set name: questions} for the named sets whose file exists."""
    return {name: load_questions(QUESTION_SETS[name]) for name in names if QUESTION_SETS[name].exists()}


def load_questions(path=QUESTIONS_PATH):
    """Read and validate the benchmark. Raises ValueError on a malformed entry.

    A question's page may be null only for imported questions (source set),
    whose evidence page isn't known.
    """
    questions, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        q = json.loads(line)
        where = f"{path.name if hasattr(path, 'name') else path}:{number}"
        for key in ("id", "type", "question", "evidence"):
            if key not in q:
                raise ValueError(f"{where}: missing {key!r}")
        if q["id"] in seen:
            raise ValueError(f"{where}: duplicate id {q['id']!r}")
        seen.add(q["id"])
        if q["type"] not in TYPES:
            raise ValueError(f"{where}: unknown type {q['type']!r}")
        answerable = q["type"] != "unanswerable"
        if answerable and (not q["evidence"] or not q.get("answer") or not q.get("paper")):
            raise ValueError(f"{where}: an answerable question needs paper, answer and evidence")
        if not answerable and q["evidence"]:
            raise ValueError(f"{where}: an unanswerable question can't have evidence")
        q.setdefault("scope", "library")
        if q["scope"] not in SCOPES:
            raise ValueError(f"{where}: unknown scope {q['scope']!r}")
        if q["scope"] == "paper" and not q.get("paper"):
            raise ValueError(f"{where}: scope 'paper' needs a paper")
        for e in q["evidence"]:
            page_ok = isinstance(e.get("page"), int) or (e.get("page") is None and q.get("source"))
            if not page_ok or not e.get("quote", "").strip():
                raise ValueError(f"{where}: evidence needs an int page and a quote")
        q["answerable"] = answerable
        questions.append(q)
    return questions


def check_evidence(questions, pages_by_paper, chunks_by_paper=None):
    """Problems with the evidence: quotes not on their page, or in no chunk.

    pages_by_paper: {arxiv_id: {page: text}}; chunks_by_paper: {arxiv_id: [text]}.
    Returns a list of messages (empty means every quote checks out).
    """
    problems = []
    for q in questions:
        for e in q["evidence"]:
            pages = pages_by_paper.get(q["paper"], {})
            if e["page"] is None:
                continue
            if not quote_in_text(e["quote"], pages.get(e["page"], ""), partial=None):
                found = [n for n, t in pages.items() if quote_in_text(e["quote"], t, partial=None)]
                problems.append(f"{q['id']}: quote not on p.{e['page']}"
                                + (f" (found on p.{found})" if found else " (not found anywhere)"))
        if chunks_by_paper is not None and q["evidence"]:
            if not any(is_relevant(text, q) for text in chunks_by_paper.get(q["paper"], [])):
                problems.append(f"{q['id']}: no chunk contains the evidence")
    return problems


# ---------- metrics ----------

def first_relevant_rank(relevant_flags):
    """1-based rank of the first True, or None."""
    return next((i + 1 for i, flag in enumerate(relevant_flags) if flag), None)


def retrieval_metrics(ranks, ks=(1, 3, 5, 10)):
    """ranks: first relevant rank per question (None = not found in the list).

    Returns {"n", "recall@k"..., "mrr@10"}; recall@k is the share of
    questions with a relevant chunk in the top k.
    """
    n = len(ranks)
    if n == 0:
        raise ValueError("no questions")
    out = {"n": n}
    for k in ks:
        out[f"recall@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n
    out["mrr@10"] = sum(1 / r for r in ranks if r is not None and r <= 10) / n
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0
