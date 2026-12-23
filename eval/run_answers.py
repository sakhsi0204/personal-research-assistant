"""Answer benchmark: Gemini alone vs the whole paper in the prompt vs RAG.

    python -m eval.run_answers                 # run (resumes from eval/results/answers.jsonl)
    python -m eval.run_answers --report        # only print the tables from saved results
    python -m eval.run_answers --limit 5       # first 5 questions of each set (a quick check)
    python -m eval.run_answers --sets qasper   # one question set only
    python -m eval.run_answers --fresh         # discard saved answers and start over

Runs on the benchmark library (data/benchmark/); see eval/import_qasper.py.

Conditions, all with the same Gemini model and temperature 0:
  closed_book  the question and the paper's title, no text (what Gemini knows)
  full_paper   every cleaned page of the paper as a passage, same prompt as RAG
  rag          the app's `ask`: hybrid search + reranker over the whole library
               (QASPER questions: over their own paper, like `ask --papers ID`)

Scoring:
  correct / partial / wrong  an LLM judge compares each answer with the
                     hand-written reference answer and evidence quotes. It
                     sees the answers of one question together, unlabelled
                     and shuffled, so it can't favour a condition.
  refused            decided by code (the NOT_IN_SOURCES marker), not the judge.
  cites evidence     decided by code: a cited passage (or page) contains a
                     quote from the evidence.
  unanswerable       questions the papers don't answer: refusing is correct.

Each answer is saved as soon as it arrives, so a rate-limit stop loses nothing.
"""

import argparse
import json
import random
import time

from pydantic import BaseModel

from app import config, database, rag, summarizer
from app.llm import LLMError, get_llm
from eval.bench_library import use_benchmark_library
from eval.benchmark import QUESTION_SETS, RESULTS_DIR, is_relevant, load_question_sets, mean

ANSWERS_PATH = RESULTS_DIR / "answers.jsonl"
JUDGE_PATH = RESULTS_DIR / "judgements.jsonl"
CONDITIONS = ("closed_book", "full_paper", "rag")
PAUSE = 4.0                     # seconds between Gemini calls (free-tier rate limits)
RATE_LIMIT_WAIT = 60.0

CLOSED_BOOK_SYSTEM = f"""You answer questions about scientific papers from your own knowledge; no text of the paper is given.
Answer briefly and precisely (at most 4 sentences). If you don't know the answer reliably, reply with exactly {rag.NOT_FOUND_MARKER}."""

JUDGE_SYSTEM = """You grade answers to a question about a scientific paper against a reference answer and evidence quoted from the paper.

<grades>
correct: states the key facts of the reference answer (numbers, names, the main reason). Extra detail is fine if it doesn't contradict the reference.
partial: gets part of the key facts right but misses or garbles another part.
wrong: misses the key facts, contradicts the reference or the evidence, or answers a different question.
</grades>

The reference may list several annotators' answers as (1), (2), ...; an answer matching any of them is correct. For a yes/no question, the yes/no must match.

Grade each answer on its own; don't compare answers with each other. Wording doesn't matter, facts do. Judge only against the reference and the evidence, not your own knowledge."""


class Grade(BaseModel):
    label: str
    grade: str          # correct | partial | wrong
    reason: str


class Judgement(BaseModel):
    grades: list[Grade]


# ---------- calling Gemini politely ----------

class DailyQuotaExhausted(Exception):
    """The API key's requests-per-day limit is used up; waiting minutes won't help."""


def is_daily_quota(error):
    text = str(error).lower()
    return "per day" in text or "perday" in text


def call(fn, *args, **kwargs):
    """Run a Gemini call, waiting and retrying when rate-limited or overloaded."""
    for attempt in range(4):
        try:
            result = fn(*args, **kwargs)
            time.sleep(PAUSE)
            return result
        except LLMError as error:
            if is_daily_quota(error):
                raise DailyQuotaExhausted(str(error)) from error
            busy = any(s in str(error) for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "overloaded"))
            if not busy or attempt == 3:
                raise
            print(f"    Gemini busy, waiting {RATE_LIMIT_WAIT:.0f}s ...", flush=True)
            time.sleep(RATE_LIMIT_WAIT * (attempt + 1))


# ---------- the three conditions ----------

def paper_sources(arxiv_id):
    row = database.get_paper(arxiv_id)
    return [rag.Source(number=page, chunk_id=None, arxiv_id=arxiv_id, title=row["title"],
                       page_start=page, page_end=page, text=text)
            for page, text in sorted(summarizer.paper_pages(row).items()) if text.strip()]


def answer_closed_book(q):
    prompt = q["question"]
    if q["paper"]:
        prompt = f"Paper: {database.get_paper(q['paper'])['title']} (arXiv {q['paper']})\n\nQuestion: {prompt}"
    result = call(get_llm().generate, prompt, system=CLOSED_BOOK_SYSTEM, temperature=0.0,
                  max_output_tokens=1024, thinking_level=config.ANSWER_THINKING_LEVEL or None)
    return {"text": result.text, "refused": rag.NOT_FOUND_MARKER in result.text and len(result.text) < 40,
            "cited_texts": [], "seconds": result.seconds, "input_tokens": result.input_tokens}


def answer_full_paper(q):
    sources = paper_sources(q["paper"])
    result = call(get_llm().generate, rag.build_prompt(q["question"], sources), system=rag.SYSTEM_PROMPT,
                  temperature=0.0, max_output_tokens=2048,
                  thinking_level=config.ANSWER_THINKING_LEVEL or None)
    by_number = {s.number: s.text for s in sources}
    cited = [n for n in rag.parse_citations(result.text) if n in by_number]
    return {"text": result.text,
            "refused": rag.NOT_FOUND_MARKER in result.text and len(result.text.strip()) <= len(rag.NOT_FOUND_MARKER) + 5,
            "cited_texts": [by_number[n] for n in cited], "seconds": result.seconds,
            "input_tokens": result.input_tokens}


def answer_rag(q):
    a = call(rag.ask, q["question"], [q["paper"]] if q.get("scope") == "paper" else None)
    return {"text": a.text, "refused": a.not_found, "cited_texts": [s.text for s in a.cited_sources],
            "invalid_citations": a.invalid_citations,
            "seconds": a.retrieval_seconds + a.generation_seconds, "input_tokens": a.input_tokens}


ANSWERERS = {"closed_book": answer_closed_book, "full_paper": answer_full_paper, "rag": answer_rag}


def applicable(q, condition):
    # A question about no particular paper has no "full paper" to send.
    return not (condition == "full_paper" and not q["paper"])


# ---------- judging ----------

def judge_prompt(q, labelled):
    evidence = "\n".join(f"- p.{e['page']}: \"{e['quote']}\"" for e in q["evidence"])
    answers = "\n\n".join(f"<answer label=\"{label}\">\n{text}\n</answer>" for label, text in labelled)
    return (f"<question>{q['question']}</question>\n\n<reference_answer>{q['answer']}</reference_answer>\n\n"
            f"<evidence>\n{evidence}\n</evidence>\n\n<answers>\n{answers}\n</answers>\n\n"
            "Grade every answer label.")


def judge(q, answers, rng):
    """Grade the non-refused answers of one question. Returns {condition: (grade, reason)}."""
    to_grade = [(c, a["text"]) for c, a in answers.items() if not a["refused"]]
    if not to_grade:
        return {}
    rng.shuffle(to_grade)
    labels = {chr(ord("A") + i): c for i, (c, _) in enumerate(to_grade)}
    prompt = judge_prompt(q, [(label, text) for label, (_, text) in zip(labels, to_grade)])
    result = call(get_llm().generate, prompt, system=JUDGE_SYSTEM, temperature=0.0,
                  max_output_tokens=1024, thinking_level=config.ANSWER_THINKING_LEVEL or None,
                  response_schema=Judgement)
    grades = Judgement.model_validate_json(result.text).grades
    out = {}
    for g in grades:
        if g.label in labels and g.grade in ("correct", "partial", "wrong"):
            out[labels[g.label]] = (g.grade, g.reason)
    missing = set(labels.values()) - set(out)
    if missing:
        raise ValueError(f"judge skipped {sorted(missing)} for {q['id']}")
    return out


# ---------- scoring ----------

def cites_evidence(q, answer):
    return any(is_relevant(text, q) for text in answer.get("cited_texts", []))


def score(questions, answers, grades):
    """Tables of results. answers/grades: {(qid, condition): ...}."""
    rows = {}
    for c in CONDITIONS:
        ans = [q for q in questions if q["answerable"] and (q["id"], c) in answers]
        una = [q for q in questions if not q["answerable"] and (q["id"], c) in answers]
        if not ans:
            continue
        verdict = []
        for q in ans:
            a = answers[(q["id"], c)]
            verdict.append("refused" if a["refused"] else grades.get((q["id"], c), ("ungraded",))[0])
        correct = [q for q, v in zip(ans, verdict) if v == "correct"]
        rows[c] = {
            "n": len(ans),
            "correct": verdict.count("correct") / len(ans),
            "partial": verdict.count("partial") / len(ans),
            "wrong": verdict.count("wrong") / len(ans),
            "refused": verdict.count("refused") / len(ans),
            "ungraded": verdict.count("ungraded"),
            "cites_evidence": (mean(cites_evidence(q, answers[(q["id"], c)]) for q in correct)
                               if c != "closed_book" and correct else None),
            "unanswerable_n": len(una),
            "unanswerable_refused": mean(answers[(q["id"], c)]["refused"] for q in una) if una else None,
            "median_seconds": sorted(answers[(q["id"], c)]["seconds"] for q in ans)[len(ans) // 2],
            "mean_input_tokens": mean(answers[(q["id"], c)]["input_tokens"] for q in ans),
        }
    return rows


def print_report(questions, answers, grades):
    rows = score(questions, answers, grades)
    if not rows:
        return rows
    names = {"closed_book": "Gemini alone (title only)", "full_paper": "Whole paper in the prompt",
             "rag": "RAG (this app, whole library)"}
    print("\n| Condition | Correct | Partial | Wrong | Refused | Cites the evidence* | Refuses unanswerable | Median latency | Input tokens |")
    print("|---|---|---|---|---|---|---|---|---|")
    pct = lambda x: "—" if x is None else f"{100 * x:.0f}%"
    for c, r in rows.items():
        una = "—" if r["unanswerable_refused"] is None else f"{pct(r['unanswerable_refused'])} of {r['unanswerable_n']}"
        print(f"| {names[c]} | {pct(r['correct'])} | {pct(r['partial'])} | {pct(r['wrong'])} | {pct(r['refused'])} | "
              f"{pct(r['cites_evidence'])} | {una} | {r['median_seconds']:.1f} s | {r['mean_input_tokens']:,.0f} |")
    n = next(iter(rows.values()))["n"] if rows else 0
    print(f"\n{n} answerable questions. *Share of correct answers that cite a passage containing the evidence.")
    if any(r["ungraded"] for r in rows.values()):
        print("Some answers are not graded yet; run again to finish.")
    return rows


# ---------- storage ----------

def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path, record):
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true", help="only print tables from saved results")
    parser.add_argument("--limit", type=int, help="only the first N questions of each set")
    parser.add_argument("--sets", nargs="+", choices=sorted(QUESTION_SETS), default=sorted(QUESTION_SETS))
    parser.add_argument("--fresh", action="store_true", help="discard saved answers and grades")
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(exist_ok=True)
    if args.fresh:
        for path in (ANSWERS_PATH, JUDGE_PATH):
            path.unlink(missing_ok=True)
    answers = {(r["id"], r["condition"]): r for r in load_jsonl(ANSWERS_PATH)}
    grades = {(r["id"], r["condition"]): (r["grade"], r["reason"]) for r in load_jsonl(JUDGE_PATH)}

    summary, stopped = {}, None
    with use_benchmark_library():
        sets = load_question_sets(args.sets)
        for name, questions in sets.items():
            if args.limit:
                questions = questions[:args.limit]
            if not args.report and not stopped:
                try:
                    run(name, questions, answers, grades)
                except DailyQuotaExhausted as error:
                    stopped = str(error)
            print(f"\n## {name}")
            summary[name] = print_report(questions, answers, grades)
    (RESULTS_DIR / "answers_summary.json").write_text(json.dumps(summary, indent=1))
    if stopped:
        print("\nStopped: the Gemini API key's daily request limit is used up. Everything so far is saved;"
              "\nrun the same command again after the limit resets to continue.\n" + stopped.splitlines()[-1])
        raise SystemExit(2)


def run(name, questions, answers, grades):
    rng = random.Random(13)
    for i, q in enumerate(questions, start=1):
        print(f"[{name} {i}/{len(questions)}] {q['id']}", flush=True)
        for c in CONDITIONS:
            if applicable(q, c) and (q["id"], c) not in answers:
                record = {"id": q["id"], "condition": c, "model": config.GEMINI_MODEL, **ANSWERERS[c](q)}
                answers[(q["id"], c)] = record
                append_jsonl(ANSWERS_PATH, record)
        mine = {c: answers[(q["id"], c)] for c in CONDITIONS if (q["id"], c) in answers}
        todo = {c: a for c, a in mine.items() if (q["id"], c) not in grades}
        if q["answerable"] and any(not a["refused"] for a in todo.values()):
            for c, (grade, reason) in judge(q, todo, rng).items():
                grades[(q["id"], c)] = (grade, reason)
                append_jsonl(JUDGE_PATH, {"id": q["id"], "condition": c, "grade": grade, "reason": reason})


if __name__ == "__main__":
    main()
