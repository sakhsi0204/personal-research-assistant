"""Build the benchmark library and import questions from QASPER.

    python -m eval.import_qasper                  # 25 papers, up to 4 questions each
    python -m eval.import_qasper --papers 40 --per-paper 3

QASPER (Dasigi et al., NAACL 2021; https://allenai.org/data/qasper; CC BY 4.0)
has questions about NLP papers on arXiv. The people who wrote the questions
had read only each paper's title and abstract, so the questions don't copy
the paper's wording; different annotators, NLP practitioners, answered them
from the full text and highlighted the evidence. We use its test split.

What this does:
  1. downloads the test split (one parquet file) into data/benchmark/qasper/
  2. builds the benchmark library in data/benchmark/ with the papers of the
     hand-written questions plus a seeded random sample of QASPER papers,
     each added like `add` does (arXiv metadata, PDF, cleaning, chunks, embeddings)
  3. keeps questions whose annotators agree on whether the paper answers
     them; an answerable question keeps the evidence sentences that can be
     found in our text of the PDF (some can't: tables, text lost by PDF
     extraction), and is dropped if none can
  4. writes eval/qasper.jsonl and prints what was kept and dropped

Your own library is never touched. Running it again reuses downloaded files.
"""

import argparse
import json
import random
import shutil

from app import config, database, library, summarizer
from eval.bench_library import benchmark_dir, use_benchmark_library
from eval.benchmark import QASPER_PATH, load_questions, quote_in_text, shingle_coverage

DATASET = "allenai/qasper"
PARQUET = "qasper/test/0000.parquet"
REVISION = "refs/convert/parquet"


# ---------- converting QASPER records ----------

def reference(answer):
    """One annotator's answer as text."""
    spans = [s.strip() for s in answer["extractive_spans"] if s.strip()]
    if spans:
        return "; ".join(spans)
    if answer["yes_no"] is not None:
        return "Yes" if answer["yes_no"] else "No"
    return (answer["free_form_answer"] or "").strip()


def answer_type(answer):
    if len(answer["extractive_spans"]):
        return "extractive"
    if answer["yes_no"] is not None:
        return "boolean"
    return "abstractive"


def convert(arxiv_id, question, question_id, answers):
    """A QASPER question as a benchmark record, or None if annotators disagree or give no evidence."""
    if not answers:
        return None
    base = {"id": f"qasper-{question_id[:10]}", "paper": arxiv_id, "scope": "paper",
            "source": "qasper", "question": " ".join(question.split())}
    flags = [bool(a["unanswerable"]) for a in answers]
    if all(flags):
        return {**base, "type": "unanswerable", "answer": None, "evidence": []}
    if any(flags):
        return None                       # some annotators found an answer, some didn't

    refs = list(dict.fromkeys(r for r in (reference(a) for a in answers) if r))
    quotes = list(dict.fromkeys(" ".join(e.split()) for a in answers for e in a["highlighted_evidence"]))
    quotes = [q for q in quotes if q]
    if not refs or not quotes:
        return None
    text = refs[0] if len(refs) == 1 else " | ".join(f"({i}) {r}" for i, r in enumerate(refs, start=1))
    return {**base, "type": "qasper", "answer_type": answer_type(answers[0]), "answer": text,
            "evidence": [{"page": None, "quote": q} for q in quotes]}


def paper_questions(row):
    """Every usable question of one QASPER paper (a parquet row)."""
    qas = row["qas"]
    out = []
    for question, question_id, answers in zip(qas["question"], qas["question_id"], qas["answers"]):
        record = convert(row["id"], question, question_id, list(answers["answer"]))
        if record:
            out.append(record)
    return out


def locate(record, pages, chunk_texts):
    """Keep the evidence found in some chunk, with the page it is on. None if nothing is found."""
    if not record["evidence"]:
        return record
    kept = []
    for e in record["evidence"]:
        if any(quote_in_text(e["quote"], text) for text in chunk_texts):
            page = max(pages, key=lambda n: shingle_coverage(e["quote"], pages[n])
                       + quote_in_text(e["quote"], pages[n], partial=None))
            kept.append({"page": page, "quote": e["quote"]})
    return {**record, "evidence": kept} if kept else None


# ---------- building the library ----------

def download():
    from huggingface_hub import hf_hub_download
    import pandas as pd
    path = hf_hub_download(DATASET, PARQUET, repo_type="dataset", revision=REVISION,
                           local_dir=benchmark_dir() / "qasper")
    return pd.read_parquet(path)


def personal_pdfs(arxiv_ids):
    """{arxiv_id: PDF path} for papers already downloaded into your library (saves re-downloading)."""
    out = {}
    for arxiv_id in arxiv_ids:
        row = database.get_paper(arxiv_id)
        if row and row["pdf_path"] and library.resolve_pdf_path(row["pdf_path"]).is_file():
            out[arxiv_id] = library.resolve_pdf_path(row["pdf_path"])
    return out


def add_paper(arxiv_id, local_pdf=None):
    if local_pdf is not None:
        config.ensure_dirs()
        target = config.PDF_DIR / library.pdf_filename(arxiv_id)
        if not target.exists():
            shutil.copy(local_pdf, target)      # download_pdf then finds it and skips the network
    return library.add_from_arxiv(arxiv_id)


def paper_text(arxiv_id):
    row = database.get_paper(arxiv_id)
    pages = summarizer.paper_pages(row)
    chunks = [c["text"] for c in database.get_chunks(row["id"])]
    return pages, chunks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--papers", type=int, default=25, help="QASPER papers to include")
    parser.add_argument("--per-paper", type=int, default=4, help="most questions per paper")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)
    if args.papers < 1 or args.per_paper < 1:
        parser.error("--papers and --per-paper must be at least 1")

    handwritten_papers = sorted({q["paper"] for q in load_questions() if q["paper"]})
    local = personal_pdfs(handwritten_papers)
    print("Downloading the QASPER test split ...", flush=True)
    data = download()
    rows = [row for _, row in data.iterrows()]
    random.Random(args.seed).shuffle(rows)

    with use_benchmark_library(must_exist=False):
        database.create_database(quiet=True)
        for arxiv_id in handwritten_papers:
            add_paper(arxiv_id, local.get(arxiv_id))
        print(f"Library: {len(handwritten_papers)} papers of the hand-written questions", flush=True)

        kept, stats = [], {"tried": 0, "too_few": 0, "failed": [], "found": 0, "not_found": 0,
                           "unanswerable": 0, "quotes_kept": 0, "quotes_total": 0}
        papers = 0
        for row in rows:
            if papers >= args.papers:
                break
            candidates = paper_questions(row)
            if len(candidates) < 2:
                stats["too_few"] += 1
                continue
            stats["tried"] += 1
            try:
                add_paper(row["id"])
            except Exception as error:           # withdrawn paper, network, unreadable PDF
                stats["failed"].append(f"{row['id']}: {error}")
                continue
            pages, chunks = paper_text(row["id"])
            located = []
            for record in candidates:
                found = locate(record, pages, chunks)
                if record["evidence"]:
                    stats["quotes_total"] += len(record["evidence"])
                    stats["quotes_kept"] += len(found["evidence"]) if found else 0
                    stats["found" if found else "not_found"] += 1
                if found:
                    located.append(found)
            located = located[:args.per_paper]
            if len(located) < 2:
                stats["too_few"] += 1
                continue
            papers += 1
            stats["unanswerable"] += sum(not q["evidence"] for q in located)
            kept += located
            print(f"  [{papers}/{args.papers}] {row['id']}  {len(located)} questions  {row['title'][:60]}", flush=True)

    QASPER_PATH.write_text("".join(json.dumps(q) + "\n" for q in kept))
    load_questions(QASPER_PATH)                   # the file must pass the same checks as ours
    print(f"\nWrote {len(kept)} questions from {papers} papers to {QASPER_PATH.relative_to(config.PROJECT_ROOT)} "
          f"({stats['unanswerable']} unanswerable).")
    print(f"Answerable questions whose evidence was found in the PDF text: {stats['found']} of "
          f"{stats['found'] + stats['not_found']}; evidence sentences found: {stats['quotes_kept']} of {stats['quotes_total']}.")
    if stats["failed"]:
        print("Papers that couldn't be added (skipped):\n  " + "\n  ".join(stats["failed"]))


if __name__ == "__main__":
    main()
