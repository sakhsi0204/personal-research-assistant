"""Tests for the evaluation code: evidence matching, metrics, question checks, scoring and judging."""

import json
import random

import pytest

from app import config, database
from app.llm import GenerationResult, LLMError
from tests.test_database import PAPER
from eval import benchmark, run_answers, run_retrieval
from eval.benchmark import (first_relevant_rank, is_relevant, load_questions, normalize,
                            quote_in_text, retrieval_metrics)


def q(**kw):
    base = {"id": "x-1", "paper": "1706.03762", "type": "detail", "question": "How many layers?",
            "answer": "Six.", "evidence": [{"page": 3, "quote": "The encoder is composed of a stack of N = 6 identical layers"}],
            "answerable": True}
    base.update(kw)
    return base


# ---------- matching ----------

def test_normalize_ignores_case_spacing_punctuation_and_hyphenation():
    assert normalize("Train-\ning, N = 6!") == normalize("training n=6") == "trainingn6"
    assert normalize(None) == ""


def test_quote_found_exactly_despite_layout_differences():
    text = "Intro.  The ENCODER is composed of a\nstack of N=6 identical\nlayers. More."
    assert quote_in_text("The encoder is composed of a stack of N = 6 identical layers", text)


def test_quote_cut_by_a_chunk_boundary_matches_partially():
    quote = "one two three four five six seven eight nine ten"
    assert quote_in_text(quote, "... one two three four five six seven")          # 7 of 10 words
    assert not quote_in_text(quote, "... one two three four five six")            # 6 of 10: too little
    assert not quote_in_text(quote, "... one two three four five six seven", partial=None)


def test_partial_match_needs_a_contiguous_run():
    quote = "one two three four five six seven eight nine ten"
    assert not quote_in_text(quote, "one two three four other five six seven eight")


def test_short_quotes_only_match_whole():
    assert quote_in_text("RAG-Seq. 44.5", "table: RAG-Seq. 44.5 56.8")
    assert not quote_in_text("RAG-Seq. 44.5 on NQ", "RAG-Seq. 44.1")
    assert not quote_in_text("alpha beta gamma delta", "alpha beta gamma")        # 3 words: too few to trust


def test_is_relevant_accepts_any_evidence_quote():
    question = q(evidence=[{"page": 1, "quote": "alpha beta gamma delta"},
                           {"page": 9, "quote": "epsilon zeta eta theta"}])
    assert is_relevant("x epsilon zeta eta theta y", question)
    assert not is_relevant("nothing here", question)


# ---------- metrics ----------

def test_first_relevant_rank():
    assert first_relevant_rank([False, True, True]) == 2
    assert first_relevant_rank([True]) == 1
    assert first_relevant_rank([False, False]) is None
    assert first_relevant_rank([]) is None


def test_retrieval_metrics_by_hand():
    m = retrieval_metrics([1, 2, 6, None])
    assert m["n"] == 4
    assert m["recall@1"] == 0.25
    assert m["recall@3"] == m["recall@5"] == 0.5
    assert m["recall@10"] == 0.75
    assert m["mrr@10"] == pytest.approx((1 + 0.5 + 1 / 6) / 4)


def test_mrr_ignores_ranks_beyond_ten():
    assert retrieval_metrics([11])["mrr@10"] == 0
    assert retrieval_metrics([10])["mrr@10"] == pytest.approx(0.1)


def test_retrieval_metrics_rejects_empty():
    with pytest.raises(ValueError):
        retrieval_metrics([])


# ---------- the question file ----------

def write(tmp_path, *records):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def test_benchmark_file_is_valid():
    questions = load_questions()
    assert len(questions) >= 50
    assert {q["type"] for q in questions} <= benchmark.TYPES
    assert sum(not q["answerable"] for q in questions) >= 5
    for paper in ("1706.03762", "2005.11401", "2510.19315", "2610.11670"):
        assert sum(q["paper"] == paper and q["answerable"] for q in questions) >= 10


def test_load_questions_marks_answerable(tmp_path):
    none = q(id="n-1", type="unanswerable", answer=None, evidence=[], paper=None)
    loaded = load_questions(write(tmp_path, q(), none))
    assert [x["answerable"] for x in loaded] == [True, False]


@pytest.mark.parametrize("bad, message", [
    ({"id": None}, None),
    ({"type": "trivia"}, "unknown type"),
    ({"evidence": []}, "needs paper"),
    ({"answer": ""}, "needs paper"),
    ({"evidence": [{"page": "3", "quote": "x"}]}, "int page"),
    ({"evidence": [{"page": 3, "quote": "  "}]}, "int page"),
    ({"type": "unanswerable"}, "can't have evidence"),
])
def test_load_questions_rejects_bad_entries(tmp_path, bad, message):
    record = q(**bad)
    if bad == {"id": None}:
        del record["id"]
        message = "missing 'id'"
    with pytest.raises(ValueError, match=message):
        load_questions(write(tmp_path, record))


def test_load_questions_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(write(tmp_path, q(), q()))


def test_check_evidence_wants_the_whole_quote_on_the_page():
    quote = "one two three four five six seven eight nine ten"
    question = q(evidence=[{"page": 2, "quote": quote}])
    problems = benchmark.check_evidence([question], {"1706.03762": {2: "one two three four five six seven eight"}})
    assert problems == ["x-1: quote not on p.2 (not found anywhere)"]


def test_check_evidence_reports_wrong_page_and_missing_chunk():
    good = q(id="good")
    moved = q(id="moved", evidence=[{"page": 4, "quote": "The encoder is composed of a stack of N = 6 identical layers"}])
    ghost = q(id="ghost", evidence=[{"page": 3, "quote": "never written anywhere at all"}])
    pages = {"1706.03762": {3: "The encoder is composed of a stack of N = 6 identical layers.", 4: "other"}}
    chunks = {"1706.03762": ["The encoder is composed of a stack of N = 6 identical layers."]}
    problems = benchmark.check_evidence([good, moved, ghost], pages, chunks)
    assert problems == ["moved: quote not on p.4 (found on p.[3])",
                        "ghost: quote not on p.3 (not found anywhere)",
                        "ghost: no chunk contains the evidence"]


# ---------- retrieval runner ----------

def test_score_and_by_type():
    questions = [q(id="a"), q(id="b", type="paraphrase", evidence=[{"page": 1, "quote": "alpha beta gamma delta"}])]
    texts = {1: "nothing", 2: "The encoder is composed of a stack of N = 6 identical layers", 3: "alpha beta gamma delta"}
    metrics, ranks = run_retrieval.score(questions, {"a": [1, 2], "b": [1, 2]}, texts)
    assert ranks == {"a": 2, "b": None}
    assert metrics["recall@5"] == 0.5
    groups = run_retrieval.groups(questions, ranks)
    assert groups["detail"]["recall@1"] == 0 and groups["detail"]["recall@3"] == 1
    assert groups["paraphrase"]["n"] == 1
    qasper = q(id="c", type="qasper", answer_type="boolean")
    assert set(run_retrieval.groups([qasper], {"c": 1})) == {"boolean"}


def test_rank_search_uses_the_search_and_passes_extra_queries(monkeypatch):
    seen = []

    def fake_search(query, top_k, arxiv_ids, mode, rerank, extra_queries):
        seen.append((query, top_k, arxiv_ids, mode, rerank, extra_queries))
        return [{"chunk_id": 7}, {"chunk_id": 3}]

    monkeypatch.setattr(run_retrieval.retriever, "search", fake_search)
    questions = [q(id="a"), q(id="b", scope="paper", paper="1911.12237")]
    ranking, latency = run_retrieval.rank_search(questions, "bm25", False, {"a": ["more"]})
    assert ranking == {"a": [7, 3], "b": [7, 3]}
    assert seen == [("How many layers?", run_retrieval.DEPTH, None, "bm25", False, ["more"]),
                    ("How many layers?", run_retrieval.DEPTH, ["1911.12237"], "bm25", False, None)]
    assert latency >= 0


def test_temporary_library_uses_a_copy_and_restores_settings(tmp_data_dir):
    database.create_database(quiet=True)
    database.add_paper(PAPER)
    before = (config.DB_PATH, database.DB_NAME, config.INDEX_DIR, config.EMBEDDING_QUERY_PREFIX)
    with run_retrieval.temporary_library(query_prefix=""):
        assert database.DB_NAME != before[1] and config.DB_PATH == database.DB_NAME
        assert config.EMBEDDING_QUERY_PREFIX == ""
        assert database.get_paper(PAPER.arxiv_id)["title"] == PAPER.title   # it's a copy of the library
        database.set_pdf_path(PAPER.arxiv_id, "elsewhere.pdf")              # changes stay in the copy
    assert (config.DB_PATH, database.DB_NAME, config.INDEX_DIR, config.EMBEDDING_QUERY_PREFIX) == before
    assert database.get_paper(PAPER.arxiv_id)["pdf_path"] != "elsewhere.pdf"


# ---------- answer runner ----------

class FakeLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate(self, prompt, **kwargs):
        self.prompts.append((prompt, kwargs))
        text = self.reply(prompt) if callable(self.reply) else self.reply
        return GenerationResult(text=text, model="fake", input_tokens=1, output_tokens=1,
                                seconds=0.0, finish_reason="STOP")


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    monkeypatch.setattr(run_answers, "PAUSE", 0)
    monkeypatch.setattr(run_answers, "RATE_LIMIT_WAIT", 0)


def test_judge_maps_shuffled_labels_back_to_conditions(monkeypatch):
    answers = {"closed_book": {"text": "seven", "refused": False},
               "full_paper": {"text": "six", "refused": False},
               "rag": {"text": "NOT", "refused": True}}

    def reply(prompt):
        grades = []
        for label in "AB":
            text = prompt.split(f'<answer label="{label}">\n')[1].split("\n</answer>")[0]
            grades.append({"label": label, "grade": "correct" if text == "six" else "wrong", "reason": "r"})
        return json.dumps({"grades": grades})

    llm = FakeLLM(reply)
    monkeypatch.setattr(run_answers, "get_llm", lambda: llm)
    for seed in range(5):                              # whatever the shuffle, grades land on the right answer
        out = run_answers.judge(q(), answers, random.Random(seed))
        assert out == {"closed_book": ("wrong", "r"), "full_paper": ("correct", "r")}
    prompt, kwargs = llm.prompts[0]
    assert "NOT" not in prompt.split("<answers>")[1]   # refused answers aren't graded
    assert "closed_book" not in prompt and "full_paper" not in prompt and "rag" not in prompt.split("<answers>")[1]
    assert kwargs["response_schema"] is run_answers.Judgement and kwargs["temperature"] == 0


def test_judge_raises_when_a_label_is_skipped(monkeypatch):
    answers = {"closed_book": {"text": "a", "refused": False}, "rag": {"text": "b", "refused": False}}
    reply = json.dumps({"grades": [{"label": "A", "grade": "correct", "reason": ""},
                                   {"label": "B", "grade": "great", "reason": ""}]})
    monkeypatch.setattr(run_answers, "get_llm", lambda: FakeLLM(reply))
    with pytest.raises(ValueError, match="skipped"):
        run_answers.judge(q(), answers, random.Random(0))


def test_judge_skips_when_everything_was_refused(monkeypatch):
    monkeypatch.setattr(run_answers, "get_llm", lambda: pytest.fail("no call expected"))
    assert run_answers.judge(q(), {"rag": {"text": "", "refused": True}}, random.Random(0)) == {}


def test_call_retries_when_busy_but_not_on_other_errors(monkeypatch):
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise LLMError("429 RESOURCE_EXHAUSTED")
        return "ok"

    assert run_answers.call(flaky) == "ok" and len(attempts) == 3

    def broken():
        attempts.append(1)
        raise LLMError("400 bad request")

    attempts.clear()
    with pytest.raises(LLMError, match="400"):
        run_answers.call(broken)
    assert len(attempts) == 1


def test_applicable():
    assert run_answers.applicable(q(), "full_paper")
    assert not run_answers.applicable(q(paper=None), "full_paper")
    assert run_answers.applicable(q(paper=None), "rag")


def test_score_counts_grades_refusals_and_citations():
    a, b = q(id="a"), q(id="b")
    none = q(id="n", type="unanswerable", answer=None, evidence=[], paper=None, answerable=False)
    evidence_text = "The encoder is composed of a stack of N = 6 identical layers"
    ans = {
        ("a", "rag"): {"refused": False, "cited_texts": [evidence_text], "seconds": 2, "input_tokens": 100},
        ("b", "rag"): {"refused": True, "cited_texts": [], "seconds": 4, "input_tokens": 300},
        ("n", "rag"): {"refused": True, "cited_texts": [], "seconds": 1, "input_tokens": 0},
        ("a", "closed_book"): {"refused": False, "cited_texts": [], "seconds": 1, "input_tokens": 10},
        ("b", "closed_book"): {"refused": False, "cited_texts": [], "seconds": 1, "input_tokens": 10},
    }
    grades = {("a", "rag"): ("correct", ""), ("a", "closed_book"): ("partial", ""), ("b", "closed_book"): ("wrong", "")}
    rows = run_answers.score([a, b, none], ans, grades)
    assert rows["rag"]["correct"] == 0.5 and rows["rag"]["refused"] == 0.5
    assert rows["rag"]["cites_evidence"] == 1.0
    assert rows["rag"]["unanswerable_refused"] == 1.0 and rows["rag"]["unanswerable_n"] == 1
    assert rows["rag"]["mean_input_tokens"] == 200
    assert rows["closed_book"]["partial"] == 0.5 and rows["closed_book"]["wrong"] == 0.5
    assert rows["closed_book"]["cites_evidence"] is None and rows["closed_book"]["unanswerable_refused"] is None
    assert "full_paper" not in rows


def test_score_flags_ungraded_answers():
    rows = run_answers.score([q(id="a")], {("a", "rag"): {"refused": False, "cited_texts": [], "seconds": 1,
                                                         "input_tokens": 1}}, {})
    assert rows["rag"]["ungraded"] == 1 and rows["rag"]["correct"] == 0


def test_cites_evidence_wants_the_quote_in_a_cited_text():
    assert not run_answers.cites_evidence(q(), {"cited_texts": ["unrelated"]})
    assert not run_answers.cites_evidence(q(), {})


# ---------- fuzzy matching, scopes, QASPER import ----------

from eval import bench_library, import_qasper
from eval.benchmark import shingle_coverage, words


def test_ligatures_and_placeholders_are_ignored():
    assert normalize("ﬁne-tuning") == "finetuning"
    assert words("trained as in BIBREF12 on Table TABREF3 .") == ["trained", "as", "in", "on", "table"]


def test_citation_inside_a_quote_still_matches():
    quote = "We use the standard SICK dataset BIBREF4 which contains 10,000 English sentence pairs annotated for relatedness"
    pdf = "We use the standard SICK dataset [Marelli et al., 2014] which contains 10,000 English sentence pairs annotated for relatedness."
    assert quote_in_text(quote, pdf)
    assert not quote_in_text(quote, pdf, partial=None)          # not exact: the citation is in the way
    assert shingle_coverage(quote, pdf) >= 0.6


def test_shared_words_in_another_order_do_not_match():
    quote = "the model is trained on the SICK dataset with ten thousand sentence pairs for relatedness"
    other = "relatedness pairs sentence thousand ten with dataset SICK the on trained is model the"
    assert shingle_coverage(quote, other) == 0
    assert not quote_in_text(quote, other)


def test_load_questions_checks_scope_and_null_pages(tmp_path):
    ok = q(id="ok", scope="paper", source="qasper", evidence=[{"page": None, "quote": "some quote text here"}])
    assert load_questions(write(tmp_path, ok))[0]["scope"] == "paper"
    assert load_questions(write(tmp_path, q()))[0]["scope"] == "library"          # default
    with pytest.raises(ValueError, match="int page"):                            # null page needs a source
        load_questions(write(tmp_path, q(evidence=[{"page": None, "quote": "x y"}])))
    with pytest.raises(ValueError, match="unknown scope"):
        load_questions(write(tmp_path, q(scope="web")))
    with pytest.raises(ValueError, match="needs a paper"):
        load_questions(write(tmp_path, q(scope="paper", paper=None, type="unanswerable", answer=None, evidence=[])))


def qa(unanswerable=False, spans=(), yes_no=None, free="", evidence=()):
    return {"unanswerable": unanswerable, "extractive_spans": list(spans), "yes_no": yes_no,
            "free_form_answer": free, "highlighted_evidence": list(evidence)}


def test_convert_answerable_merges_annotators():
    record = import_qasper.convert("1911.12237", "  How big is  the corpus? ", "abcdef0123456789", [
        qa(spans=["16k dialogues"], evidence=["The corpus has 16k dialogues .", ""]),
        qa(free="about 16,000 dialogues", evidence=["The corpus has 16k dialogues ."]),
        qa(spans=["16k dialogues"], evidence=["Each was written by linguists ."]),
    ])
    assert record["id"] == "qasper-abcdef0123" and record["scope"] == "paper" and record["source"] == "qasper"
    assert record["question"] == "How big is the corpus?"
    assert record["type"] == "qasper" and record["answer_type"] == "extractive"
    assert record["answer"] == "(1) 16k dialogues | (2) about 16,000 dialogues"
    assert [e["quote"] for e in record["evidence"]] == ["The corpus has 16k dialogues .", "Each was written by linguists ."]
    assert all(e["page"] is None for e in record["evidence"])


def test_convert_yes_no_unanswerable_and_disagreement():
    yes = import_qasper.convert("p", "Is it public?", "q1", [qa(yes_no=True, evidence=["It is public ."])])
    assert yes["answer"] == "Yes" and yes["answer_type"] == "boolean"
    no = import_qasper.convert("p", "Is it public?", "q1", [qa(yes_no=False, evidence=["Not released ."])])
    assert no["answer"] == "No"
    none = import_qasper.convert("p", "Q?", "q2", [qa(unanswerable=True), qa(unanswerable=True)])
    assert none["type"] == "unanswerable" and none["evidence"] == [] and none["answer"] is None
    assert import_qasper.convert("p", "Q?", "q3", [qa(unanswerable=True), qa(spans=["x"], evidence=["x ."])]) is None
    assert import_qasper.convert("p", "Q?", "q4", [qa(spans=["x"])]) is None          # no evidence
    assert import_qasper.convert("p", "Q?", "q5", []) is None


def test_converted_records_pass_the_question_checks(tmp_path):
    a = import_qasper.convert("p", "Q?", "q1", [qa(spans=["x"], evidence=["the evidence sentence ."])])
    b = import_qasper.convert("p", "Q?", "q2", [qa(unanswerable=True)])
    loaded = load_questions(write(tmp_path, a, b))
    assert [x["answerable"] for x in loaded] == [True, False]


def test_locate_keeps_found_evidence_with_its_page():
    record = {"evidence": [{"page": None, "quote": "the corpus contains sixteen thousand dialogues written by linguists"},
                           {"page": None, "quote": "this sentence is nowhere in the paper at all"}]}
    pages = {1: "Intro text.", 2: "We note the corpus contains sixteen thousand dialogues written by linguists."}
    found = import_qasper.locate(record, pages, [pages[2]])
    assert found["evidence"] == [{"page": 2, "quote": record["evidence"][0]["quote"]}]
    assert import_qasper.locate({"evidence": record["evidence"][1:]}, pages, [pages[2]]) is None
    unanswerable = {"evidence": []}
    assert import_qasper.locate(unanswerable, pages, []) is unanswerable


def test_benchmark_library_switches_paths_and_restores(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    before = {n: getattr(config, n) for n in bench_library.PATHS} | {"DB_NAME": database.DB_NAME}
    with pytest.raises(FileNotFoundError, match="import_qasper"):
        with bench_library.use_benchmark_library():
            pass
    with bench_library.use_benchmark_library(must_exist=False) as target:
        assert target == tmp_path / "data" / "benchmark"
        assert config.DB_PATH == database.DB_NAME == target / "benchmark.db"
        assert config.PDF_DIR == target / "pdfs" and config.INDEX_DIR == target / "indexes"
    assert {n: getattr(config, n) for n in bench_library.PATHS} | {"DB_NAME": database.DB_NAME} == before


def test_rag_answers_qasper_questions_from_their_paper(monkeypatch):
    calls = []

    class FakeAnswer:
        text, not_found, cited_sources, invalid_citations = "a", False, [], []
        retrieval_seconds = generation_seconds = 0.0
        input_tokens = 1

    monkeypatch.setattr(run_answers.rag, "ask", lambda question, ids=None: calls.append(ids) or FakeAnswer())
    run_answers.answer_rag(q(scope="paper", paper="1911.12237"))
    run_answers.answer_rag(q())
    assert calls == [["1911.12237"], None]


def test_imported_file_is_valid_if_present():
    if not benchmark.QASPER_PATH.exists():
        pytest.skip("eval/qasper.jsonl not built")
    questions = load_questions(benchmark.QASPER_PATH)
    assert len(questions) >= 50
    assert all(x["scope"] == "paper" and x["source"] == "qasper" for x in questions)
    assert all(e["page"] is not None for x in questions for e in x["evidence"])   # locate() filled pages


def test_check_evidence_skips_the_page_check_when_the_page_is_unknown():
    quote = "the corpus contains sixteen thousand dialogues written by linguists"
    question = q(source="qasper", evidence=[{"page": None, "quote": quote}])
    pages = {"1706.03762": {1: "unrelated"}}
    assert benchmark.check_evidence([question], pages, {"1706.03762": [quote]}) == []
    assert benchmark.check_evidence([question], pages, {"1706.03762": ["unrelated"]}) == \
        ["x-1: no chunk contains the evidence"]


def test_daily_quota_stops_at_once_instead_of_waiting(monkeypatch):
    attempts = []

    def out_of_quota():
        attempts.append(1)
        raise LLMError("Gemini rate limit reached. Generate content requests per day limit exceeded on Free Tier.")

    with pytest.raises(run_answers.DailyQuotaExhausted):
        run_answers.call(out_of_quota)
    assert len(attempts) == 1


def test_run_stops_cleanly_and_keeps_answers_on_daily_quota(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_answers, "ANSWERS_PATH", tmp_path / "a.jsonl")
    monkeypatch.setattr(run_answers, "JUDGE_PATH", tmp_path / "j.jsonl")
    monkeypatch.setattr(run_answers, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_answers, "use_benchmark_library", lambda: __import__("contextlib").nullcontext())
    monkeypatch.setattr(run_answers, "load_question_sets", lambda names: {"handwritten": [q(id="a"), q(id="b")]})
    served = []

    def answerer(question):
        if served:
            raise run_answers.DailyQuotaExhausted("requests per day limit exceeded")
        served.append(question["id"])
        return {"text": "NOT", "refused": True, "cited_texts": [], "seconds": 1.0, "input_tokens": 1}

    monkeypatch.setattr(run_answers, "ANSWERERS", {c: answerer for c in run_answers.CONDITIONS})
    with pytest.raises(SystemExit) as stop:
        run_answers.main(["--sets", "handwritten"])
    assert stop.value.code == 2
    saved = [json.loads(line) for line in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert [(r["id"], r["condition"]) for r in saved] == [("a", "closed_book")]
    assert "daily request limit" in capsys.readouterr().out
