"""Tests for the Streamlit dashboard: the pure helpers, and every tab driven headlessly with AppTest.

AppTest runs the app in this process, so the fixtures' temporary library,
fake arXiv client, fake embedder and reranker apply, and Gemini calls are
replaced with fakes.
"""

import pytest
from streamlit.testing.v1 import AppTest

from app import arxiv_client, config, database, library, rag, summarizer
from app.arxiv_client import Paper, SearchOutcome
from app.llm import LLMError
from dashboard import helpers
from tests.conftest import FakeClient, make_result

APP = str(config.PROJECT_ROOT / "dashboard" / "streamlit_app.py")

PAPER = Paper(arxiv_id="1706.03762", title="Attention Is All You Need", authors=["A", "B", "C", "D"],
              abstract="We propose the *Transformer*.", published="2017-06-12",
              pdf_url="https://arxiv.org/pdf/1706.03762v7", primary_category="cs.CL")


def summary(cached=True, **sections):
    content = {"problem": [{"text": "Recurrence is slow", "pages": [1]}],
               "method": [{"text": "Use attention_only", "pages": [2, 3]}],
               "key_results": [{"text": "28.4 BLEU", "pages": []}], "limitations": []}
    content.update(sections)
    return summarizer.Summary(arxiv_id="1706.03762", title="Attention", sections=content, model="gemini-x",
                              cached=cached, created_at="2026-12-23 10:00:00", omitted_pages=[],
                              invalid_pages=[])


def source(number, arxiv_id="1706.03762", text="passage text"):
    return rag.Source(number=number, chunk_id=number, arxiv_id=arxiv_id, title="Attention",
                      page_start=3, page_end=4 if number == 1 else 3, text=text)


def answer(**kw):
    base = dict(question="q", text="Dropout is 0.1 [1].", sources=[source(1), source(2)], cited=[1],
                model="gemini-x", input_tokens=100, output_tokens=20)
    base.update(kw)
    return rag.Answer(**base)


# ---------- helpers ----------

def test_escape_keeps_markdown_symbols_literal():
    assert helpers.escape("a *b* _c_ $x$ [1]\n  next") == r"a \*b\* \_c\_ \$x\$ \[1\] next"
    assert helpers.escape(None) == ""


def test_short_authors_and_caption():
    assert helpers.short_authors(["A", "B", "C", "D", "E"]) == "A, B, C + 2 more"
    assert helpers.short_authors(["A"]) == "A"
    assert helpers.short_authors([]) == "Unknown authors"
    caption = helpers.paper_caption({"authors": ["A_b"], "published": None, "arxiv_id": "1706.03762"})
    assert caption == r"A\_b, no date, arXiv `1706.03762`"
    assert helpers.count_label(1, "paper") == "1 paper"
    assert helpers.count_label(0, "paper") == "0 papers"


def test_library_status():
    assert helpers.library_status({"pdf_path": None}) == "No PDF, so it can't be searched"
    assert helpers.library_status({"pdf_path": "x.pdf", "chunk_count": 7}) == "PDF saved, 7 chunks"
    assert helpers.library_status({"pdf_path": "x.pdf", "chunk_count": 1}) == "PDF saved, 1 chunk"


def test_mark_citations():
    assert helpers.mark_citations("Dropout is 0.1 [1]; see [2, 4].") == "Dropout is 0.1 `[1]`; see `[2, 4]`."
    assert helpers.mark_citations("a [link](http://x) and [n] and `[3]`") == "a [link](http://x) and [n] and `[3]`"
    assert helpers.mark_citations(None) == ""


def test_filter_papers_matches_every_word_anywhere():
    papers = [{"title": "Attention Is All You Need", "arxiv_id": "1706.03762", "authors": ["Ashish Vaswani"]},
              {"title": "Retrieval-Augmented Generation", "arxiv_id": "2005.11401", "authors": ["Patrick Lewis"]}]
    assert helpers.filter_papers(papers, "") == papers
    assert [p["arxiv_id"] for p in helpers.filter_papers(papers, "VASWANI attention")] == ["1706.03762"]
    assert [p["arxiv_id"] for p in helpers.filter_papers(papers, "2005")] == ["2005.11401"]
    assert helpers.filter_papers(papers, "attention lewis") == []


def test_pages_label():
    assert helpers.pages_label([]) == ""
    assert helpers.pages_label([4]) == "(p.4)"
    assert helpers.pages_label([2, 5]) == "(pp.2, 5)"


def test_summary_markdown():
    text = helpers.summary_markdown(summary())
    assert text.splitlines()[0] == "**Problem**"
    assert "- Recurrence is slow (p.1)" in text
    assert r"- Use attention\_only (pp.2, 3)" in text
    assert "- 28.4 BLEU\n" in text + "\n"                               # no pages: no label
    assert text.endswith("**Limitations**\n- The paper doesn't state any.")
    assert "- (none)" in helpers.summary_markdown(summary(method=[]))


def test_answer_notes_for_a_clean_answer():
    assert helpers.answer_notes(answer(), rewrite_used=False) == []


def test_answer_notes_warn_about_bad_citations():
    notes = helpers.answer_notes(answer(invalid_citations=[7, 9]), False)
    assert notes == [("warning", "The answer cites [7], [9], which are not among the 2 passages it was "
                                 "given. Treat those claims with care.")]
    one = helpers.answer_notes(answer(invalid_citations=[7]), False)[0][1]
    assert "[7], which is not among" in one
    assert helpers.answer_notes(answer(cited=[]), False) == [
        ("warning", "The answer cites no passages, so it can't be checked.")]


def test_answer_notes_for_not_found_suggest_rewrite_only_if_unused():
    missing = answer(not_found=True, cited=[])
    tip = helpers.answer_notes(missing, rewrite_used=False)
    assert len(tip) == 1 and tip[0][0] == "info" and "Rewrite the search" in tip[0][1]
    assert "Rewrite the search" not in helpers.answer_notes(missing, rewrite_used=True)[0][1]
    empty = helpers.answer_notes(answer(sources=[], not_found=True, cited=[]), False)
    assert empty == [("info", "No passages matched. Add papers in the Search tab.")]


def test_answer_notes_uncovered_truncated_and_rewrite_error():
    a = answer(papers=["1706.03762", "2005.11401"], truncated=True, rewrite_error="429 quota\nmore detail")
    texts = [t for _, t in helpers.answer_notes(a, True)]
    assert any("No cited passage from 2005.11401" in t for t in texts)
    assert "The answer was cut off because it hit the length limit." in texts
    assert any(t.endswith("(429 quota).") for t in texts)


def test_source_label():
    assert helpers.source_label(source(1), True) == "[1] Attention, pp.3-4, arXiv 1706.03762"
    assert helpers.source_label(source(2), False) == "[2] Attention, p.3, arXiv 1706.03762, not cited"


# ---------- the app ----------

@pytest.fixture
def app(tmp_data_dir, monkeypatch, sample_pdf):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    client = FakeClient(results_by_id={"1706.03762": make_result(pdf_href=sample_pdf.as_uri())},
                        search_results=[make_result(pdf_href=sample_pdf.as_uri())])
    monkeypatch.setattr(arxiv_client, "_client", client)
    return AppTest.from_file(APP, default_timeout=30)


def added(app):
    library.add_from_arxiv("1706.03762")
    return app.run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def labels(at, kind):
    return [e.value for e in getattr(at, kind)]


def test_app_starts_with_three_tabs(app):
    at = app.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Ask", "Library", "Search"]
    assert "Your library is empty. Find papers in the Search tab." in labels(at, "info")
    assert not at.warning                                                  # key is set


def test_app_warns_without_an_api_key(app, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    assert any("GEMINI_API_KEY" in w for w in labels(app.run(), "warning"))


def test_search_and_add_a_paper(app):
    at = app.run()
    at.text_input(key="search_query").input("attention")
    at = button(at, "Search").click().run()
    assert any("Attention Is All You Need" in m for m in labels(at, "markdown"))
    assert any("arXiv `1706.03762`" in c for c in labels(at, "caption"))
    assert "1 result from arXiv" in labels(at, "caption")

    at = at.button(key="add_1706.03762").click().run()
    assert not at.exception
    assert database.get_paper("1706.03762")["pdf_path"]                   # really added, with its PDF
    assert any(s.startswith("Added 1706.03762 (1 chunks)") for s in labels(at, "success"))
    done = at.button(key="add_1706.03762")
    assert done.label == "In your library" and done.disabled


def test_search_needs_words(app):
    at = button(app.run(), "Search").click().run()
    assert "Type something to search for." in labels(at, "warning")


def test_search_without_results_and_with_fallback(app, monkeypatch):
    monkeypatch.setattr(arxiv_client, "search_arxiv", lambda q, max_results: SearchOutcome([]))
    at = app.run()
    at.text_input(key="search_query").input("zzz")
    at = button(at, "Search").click().run()
    assert "No results." in labels(at, "info")

    monkeypatch.setattr(arxiv_client, "search_arxiv", lambda q, max_results: SearchOutcome([PAPER], True))
    at = button(at, "Search").click().run()
    assert any("match some of them" in i for i in labels(at, "info"))
    assert any(r"\*Transformer\*" in m for m in labels(at, "markdown"))   # abstract shown literally


def test_search_errors_are_shown(app, monkeypatch):
    def broken(query, max_results):
        raise ValueError("max_results must be at least 1")

    monkeypatch.setattr(arxiv_client, "search_arxiv", broken)
    at = app.run()
    at.text_input(key="search_query").input("x")
    at = button(at, "Search").click().run()
    assert not at.exception
    assert labels(at, "error") == ["Search failed: max_results must be at least 1"]


def test_add_failure_is_shown(app, monkeypatch):
    monkeypatch.setattr(arxiv_client, "search_arxiv", lambda q, max_results: SearchOutcome([PAPER]))

    def broken(arxiv_id):
        raise LookupError("arXiv has no paper with ID 1706.03762")

    monkeypatch.setattr(library, "add_from_arxiv", broken)
    at = app.run()
    at.text_input(key="search_query").input("x")
    at = button(at, "Search").click().run()
    at = at.button(key="add_1706.03762").click().run()
    assert labels(at, "error") == ["Couldn't add 1706.03762: arXiv has no paper with ID 1706.03762"]


def test_library_lists_and_filters(app):
    at = added(app)
    assert "Attention Is All You Need  `1706.03762`" in [e.label for e in at.expander]
    assert any(c.endswith("PDF saved, 1 chunk.") for c in labels(at, "caption"))
    at.text_input(key="library_filter").input("nothing like this").run()
    assert "No paper matches the filter." in labels(at, "info")


def test_library_summary(app, monkeypatch):
    calls = []
    monkeypatch.setattr(summarizer, "summarize", lambda i, refresh: calls.append((i, refresh)) or summary(cached=False))
    at = added(app)
    assert at.button(key="summarize_1706.03762").label == "Summarize"   # none saved yet
    with pytest.raises(KeyError):
        at.button(key="refresh_1706.03762")                              # no rewrite before there's one
    at = at.button(key="summarize_1706.03762").click().run()
    assert calls == [("1706.03762", False)]
    assert any("Recurrence is slow (p.1)" in m for m in labels(at, "markdown"))
    assert "New summary by `gemini-x`, `2026-12-23`" in labels(at, "caption")

    database.save_summary(database.get_paper("1706.03762")["id"], "{}", "gemini-x", "h")
    at = at.run()
    assert at.button(key="summarize_1706.03762").label == "Show summary"
    at = at.button(key="refresh_1706.03762").click().run()
    assert calls[-1] == ("1706.03762", True)


def test_library_summary_error(app, monkeypatch):
    def broken(arxiv_id, refresh):
        raise LLMError("Gemini rate limit reached")

    monkeypatch.setattr(summarizer, "summarize", broken)
    at = added(app).button(key="summarize_1706.03762").click().run()
    assert labels(at, "error") == ["Couldn't summarize 1706.03762: Gemini rate limit reached"]


def test_summarize_is_disabled_without_a_pdf(app):
    library.add_from_arxiv("1706.03762", download=False)
    assert app.run().button(key="summarize_1706.03762").disabled


def test_remove_asks_first_and_can_be_cancelled(app):
    at = added(app).button(key="remove_1706.03762").click().run()
    assert any("This removes the paper" in w for w in labels(at, "warning"))
    assert database.get_paper("1706.03762") is not None                   # nothing removed yet
    at = at.button(key="cancel_1706.03762").click().run()
    assert database.get_paper("1706.03762") is not None
    assert not any("This removes the paper" in w for w in labels(at, "warning"))


def test_remove_after_confirming(app):
    at = added(app).button(key="remove_1706.03762").click().run()
    at = at.button(key="confirm_1706.03762").click().run()
    assert database.get_paper("1706.03762") is None
    assert "Removed 1706.03762 (1 chunks)." in labels(at, "success")
    assert "Your library is empty. Find papers in the Search tab." in labels(at, "info")


def test_ask_shows_answer_sources_and_passes_options(app, monkeypatch):
    calls = []

    def fake_ask(question, arxiv_ids=None, top_k=None, rewrite=False):
        calls.append((question, arxiv_ids, top_k, rewrite))
        return answer(search_queries=["dropout rate transformer"])

    monkeypatch.setattr(rag, "ask", fake_ask)
    at = added(app)
    at.multiselect(key="ask_papers").select("1706.03762")
    at.selectbox(key="ask_passages").select(8)
    at.toggle(key="ask_rewrite").set_value(True)
    at = at.chat_input(key="ask_input").set_value("What dropout rate?").run()
    assert not at.exception
    assert calls == [("What dropout rate?", ["1706.03762"], 8, True)]
    assert "Dropout is 0.1 `[1]`." in labels(at, "markdown")
    expanders = [e.label for e in at.expander]
    assert "[1] Attention, pp.3-4, arXiv 1706.03762" in expanders
    assert not any(label.startswith("[2]") for label in expanders)         # uncited passage hidden by default
    assert any("Also searched for: dropout rate transformer" in c for c in labels(at, "caption"))
    assert any(c.startswith("Searched 1 chosen paper. `gemini-x`") for c in labels(at, "caption"))

    at.toggle(key="ask_show_all").set_value(True)
    at = at.run()                                                          # history is kept across reruns
    assert any(label.startswith("[2] Attention, p.3") and label.endswith("not cited") for label in
               [e.label for e in at.expander])
    assert len(calls) == 1                                                 # re-showing doesn't ask again


def test_ask_defaults_and_clear(app, monkeypatch):
    calls = []
    monkeypatch.setattr(rag, "ask", lambda q, arxiv_ids=None, top_k=None, rewrite=False:
                        calls.append((arxiv_ids, top_k, rewrite)) or answer(not_found=True, cited=[]))
    at = added(app).chat_input(key="ask_input").set_value("Unknown thing?").run()
    assert calls == [(None, None, False)]
    assert any(c.startswith("Searched 1 paper in your library.") for c in labels(at, "caption"))
    assert any("Rewrite the search" in i for i in labels(at, "info"))
    at = button(at, "Clear conversation").click().run()
    assert "Dropout is 0.1 `[1]`." not in labels(at, "markdown")
    assert not any("Rewrite the search" in i for i in labels(at, "info"))


def test_ask_shows_bad_citation_warnings(app, monkeypatch):
    monkeypatch.setattr(rag, "ask", lambda q, **kw: answer(invalid_citations=[7]))
    at = added(app).chat_input(key="ask_input").set_value("q").run()
    assert any("cites [7]" in w for w in labels(at, "warning"))


def test_ask_errors_are_shown(app, monkeypatch):
    def broken(question, **kw):
        raise LLMError("Gemini rate limit reached")

    monkeypatch.setattr(rag, "ask", broken)
    at = added(app).chat_input(key="ask_input").set_value("q").run()
    assert not at.exception
    assert labels(at, "error") == ["Couldn't answer: Gemini rate limit reached"]


def test_ask_with_an_empty_library(app, monkeypatch):
    monkeypatch.setattr(rag, "ask", lambda *a, **kw: pytest.fail("no question should be sent"))
    at = app.run().chat_input(key="ask_input").set_value("q").run()
    assert "Your library is empty. Add papers in the Search tab first." in labels(at, "info")



def test_stylesheet_inlines_its_imports_and_keeps_the_stamp_first():
    css = helpers.stylesheet()
    assert css.startswith("/* Hallmark · shape: app screen")
    assert "@import url(" not in css
    assert "--color-paper:" in css and "overflow-x: clip" in css          # tokens.css and base.css inlined
    assert css.index("--color-paper:") < css.index(".app-bar {")           # tokens before the rules that use them


def test_stylesheet_refuses_text_the_sanitizer_would_drop(tmp_path, monkeypatch):
    (tmp_path / "console.css").write_text("/* a <style> mention */ body { color: red; }")
    monkeypatch.setattr(helpers, "STYLE_DIR", tmp_path)
    with pytest.raises(ValueError, match="drop it"):
        helpers.stylesheet()
