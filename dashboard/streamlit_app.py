"""Personal Research Assistant dashboard: Search, Library and Ask tabs.

    streamlit run dashboard/streamlit_app.py

The search models load once per server and stay loaded, so questions after
the first are answered without the CLI's ~5 s start-up.
"""

import html
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:         # `streamlit run` only puts dashboard/ on the path
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st                         # noqa: E402

from app import arxiv_client, config, database, library, rag, summarizer   # noqa: E402
from app.llm import LLMError                   # noqa: E402
from app.main import NETWORK_ERRORS            # noqa: E402  (the CLI's list, so both handle the same errors)
from dashboard import helpers                  # noqa: E402
PASSAGE_CHOICES = ["Auto", 3, 5, 8, 10]

def key_is_set():
    return bool(config.GEMINI_API_KEY) and config.GEMINI_API_KEY != "your-key-here"


def app_bar(paper_count):
    key = ('<li>Gemini key <span class="measured">set</span></li>' if key_is_set()
           else '<li class="app-bar__key--missing">Gemini key not set</li>')
    st.html(f'''<header class="app-bar">
  <p class="app-bar__name">Research assistant</p>
  <ul class="app-bar__facts">
    <li>Library <span class="measured">{html.escape(helpers.count_label(paper_count, "paper"))}</span></li>
    {key}
  </ul>
</header>''')


def library_papers():
    database.create_database(quiet=True)
    return database.list_papers()


# ---------- Search ----------

def search_tab():
    with st.form("search_form", border=False):
        words, size, go = st.columns([6, 1.3, 1], vertical_alignment="bottom")
        query = words.text_input("Search arXiv: words, an arXiv ID, or arXiv syntax (ti:, au:, \"phrases\")",
                                 key="search_query")
        count = size.number_input("Results", 1, 30, 10, key="search_count")
        submitted = go.form_submit_button("Search", type="primary", use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning("Type something to search for.")
        else:
            try:
                with st.spinner("Searching arXiv ..."):
                    st.session_state.search = arxiv_client.search_arxiv(query, max_results=count)
            except (ValueError, *NETWORK_ERRORS) as error:
                st.session_state.search = None
                st.error(f"Search failed: {error}")

    outcome = st.session_state.get("search")
    if outcome is None:
        return
    if not outcome.papers:
        st.info("No results.")
        return
    if outcome.used_fallback:
        st.info("No paper matched every word, so these results match some of them.")

    saved = {p["arxiv_id"] for p in library_papers()}
    st.caption(f"{helpers.count_label(len(outcome.papers), 'result')} from arXiv")
    for paper in outcome.papers:
        with st.container(key=f"result_{paper.arxiv_id}"):          # a ruled row; the Abstract is its only panel
            st.markdown(f"**{helpers.escape(paper.title)}**")
            st.caption(helpers.paper_caption({"authors": paper.authors, "published": paper.published,
                                              "arxiv_id": paper.arxiv_id}))
            with st.expander("Abstract"):
                st.markdown(helpers.escape(paper.abstract))
            if paper.arxiv_id in saved:
                st.button("In your library", key=f"add_{paper.arxiv_id}", disabled=True)
            elif st.button("Add to library", key=f"add_{paper.arxiv_id}"):
                add_paper(paper.arxiv_id)


def add_paper(arxiv_id):
    try:
        with st.spinner(f"Adding {arxiv_id}: downloading, reading and indexing the PDF ..."):
            row = library.add_from_arxiv(arxiv_id)
    except (ValueError, LookupError, OSError, *NETWORK_ERRORS) as error:
        st.error(f"Couldn't add {arxiv_id}: {error}")
        return
    st.session_state.flash = f"Added {arxiv_id} ({row['chunk_count']} chunks). It's in the Library and can be asked about."
    st.rerun()


# ---------- Library ----------

def library_tab():
    papers = library_papers()
    if not papers:
        st.info("Your library is empty. Find papers in the Search tab.")
        return
    shown = helpers.filter_papers(papers, st.text_input("Filter by title, author or arXiv ID", key="library_filter"))
    if not shown:
        st.info("No paper matches the filter.")
    elif len(shown) < len(papers):
        st.caption(f"{len(shown)} of {helpers.count_label(len(papers), 'paper')}")
    with st.container(key="library_list"):                 # one ruled panel, not a box per paper
        for paper in shown:
            with st.expander(f"{paper['title']}  `{paper['arxiv_id']}`"):
                paper_details(paper)


def paper_details(paper):
    arxiv_id = paper["arxiv_id"]
    st.caption(f"{helpers.escape(helpers.short_authors(paper['authors']))}, {paper.get('published') or 'no date'}. "
               f"{helpers.library_status(paper)}.")
    st.markdown(f"[arxiv.org/abs/{arxiv_id}]({helpers.ARXIV_ABS}{arxiv_id})")
    st.markdown(helpers.escape(paper["abstract"]) or "_No abstract saved._")

    summaries = st.session_state.setdefault("summaries", {})
    has_saved = database.get_summary(paper["id"]) is not None
    actions = st.container(horizontal=True, key=f"actions_{arxiv_id}")
    if actions.button("Show summary" if has_saved else "Summarize", key=f"summarize_{arxiv_id}",
                   disabled=not paper["pdf_path"]):
        make_summary(arxiv_id, refresh=False)
    if has_saved and actions.button("Rewrite summary", key=f"refresh_{arxiv_id}"):
        make_summary(arxiv_id, refresh=True)
    if actions.button("Remove from library", key=f"remove_{arxiv_id}"):
        st.session_state.confirm_remove = arxiv_id

    if summaries.get(arxiv_id):
        summary = summaries[arxiv_id]
        note = "Saved summary" if summary.cached else "New summary"
        st.caption(f"{note} by `{summary.model}`, `{(summary.created_at or '')[:10]}`")
        st.markdown(helpers.summary_markdown(summary))

    if st.session_state.get("confirm_remove") == arxiv_id:
        st.warning("This removes the paper with its chunks, embeddings, summary and downloaded PDF.")
        answer = st.container(horizontal=True)
        if answer.button("Yes, remove it", key=f"confirm_{arxiv_id}", type="primary"):
            removed = library.remove_paper(arxiv_id)
            st.session_state.confirm_remove = None
            summaries.pop(arxiv_id, None)
            st.session_state.flash = f"Removed {arxiv_id} ({removed['chunks']} chunks)."
            st.rerun()
        if answer.button("Cancel", key=f"cancel_{arxiv_id}"):
            st.session_state.confirm_remove = None
            st.rerun()


def make_summary(arxiv_id, refresh):
    try:
        with st.spinner("Summarizing with Gemini (10-30 s) ..." if refresh else "Loading the summary ..."):
            st.session_state.summaries[arxiv_id] = summarizer.summarize(arxiv_id, refresh=refresh)
    except (KeyError, FileNotFoundError, ValueError, LLMError) as error:
        message = error.args[0] if isinstance(error, KeyError) else error
        st.error(f"Couldn't summarize {arxiv_id}: {message}")


# ---------- Ask ----------

def ask_tab():
    papers = library_papers()
    titles = {p["arxiv_id"]: p["title"] for p in papers if p["arxiv_id"]}
    with st.expander("Options"):
        chosen = st.multiselect("Only these papers (empty = whole library)", list(titles),
                                format_func=lambda i: f"{titles[i][:70]} ({i})", key="ask_papers")
        passages = st.selectbox("Passages" + (" per paper" if len(chosen) >= 2 else ""),
                                PASSAGE_CHOICES, key="ask_passages")
        rewrite = st.toggle("Rewrite the search (one extra Gemini request)", key="ask_rewrite",
                            help="Gemini turns the question into search queries using the papers' abstracts. "
                                 "Helps when your wording differs from the paper's; off by default because "
                                 "on average it made search worse in the benchmark.")
        show_all = st.toggle("Show every passage sent to Gemini", key="ask_show_all")

    history = st.session_state.setdefault("chat", [])
    scope = (helpers.count_label(len(chosen), "chosen paper") if chosen
             else helpers.count_label(len(papers), "paper") + " in your library")
    # The conversation is drawn into a container above the input, so the input stays put under the
    # newest answer instead of jumping below it on the next rerun.
    conversation = st.container()
    question = st.chat_input("Ask a question about your papers", key="ask_input")
    with conversation:
        for turn in history:
            show_turn(turn, show_all)
        if not history and not question:
            st.html(f'''<div class="empty-state"><strong>Ask a question of {html.escape(scope)}.</strong>
Answers quote the passages they rest on as numbered citations, listed under each answer with their pages.</div>''')
        if question:
            ask_question(question, papers, chosen, passages, rewrite, scope, show_all, history)

    if history and st.button("Clear conversation", key="clear_chat"):
        history.clear()
        st.rerun()


def ask_question(question, papers, chosen, passages, rewrite, scope, show_all, history):
    if not papers:
        st.info("Your library is empty. Add papers in the Search tab first.")
        return
    try:
        with st.spinner("Searching your papers and asking Gemini ..."):
            answer = rag.ask(question, arxiv_ids=chosen or None,
                             top_k=None if passages == "Auto" else int(passages), rewrite=rewrite)
    except (ValueError, KeyError, LLMError, *NETWORK_ERRORS) as error:
        st.error(f"Couldn't answer: {error.args[0] if isinstance(error, KeyError) else error}")
        return
    turn = {"question": question, "answer": answer, "rewrite": rewrite, "scope": scope}
    history.append(turn)
    show_turn(turn, show_all)


def show_turn(turn, show_all):
    answer = turn["answer"]
    with st.chat_message("user"):
        st.markdown(helpers.escape(turn["question"]))
    with st.chat_message("assistant"):
        st.markdown(helpers.mark_citations(answer.text))
        for kind, text in helpers.answer_notes(answer, turn["rewrite"]):
            (st.warning if kind == "warning" else st.info)(text)
        cited = answer.cited_sources
        if cited:
            st.html('<p class="ledger-head">Sources</p>')
            for source in cited:
                with st.expander(helpers.source_label(source, cited=True)):
                    st.text(source.text)
        if show_all and answer.sources:
            st.html('<p class="ledger-head">Every passage sent to Gemini</p>')
            for source in answer.sources:
                with st.expander(helpers.source_label(source, source.number in answer.cited)):
                    st.text(source.text)
        if answer.search_queries:
            st.caption("Also searched for: " + "; ".join(answer.search_queries))
        if answer.model:
            st.caption(f"Searched {turn.get('scope', 'your library')}. `{answer.model}`, `{answer.input_tokens}` tokens in, `{answer.output_tokens}` out. "
                       f"Search `{answer.retrieval_seconds:.1f} s`, answer `{answer.generation_seconds:.1f} s`.")


# ---------- page ----------

def main():
    st.set_page_config(page_title="Research assistant", layout="wide")
    st.html(f"<style>{helpers.stylesheet()}</style>")
    app_bar(len(library_papers()))
    if not key_is_set():
        st.warning("GEMINI_API_KEY isn't set in .env: Search and Library work, but answers and summaries need it.")
    if st.session_state.get("flash"):            # a message from the run before a st.rerun()
        st.success(st.session_state.pop("flash"))
    ask, lib, search = st.tabs(["Ask", "Library", "Search"])   # Ask is the main job, so it opens first
    with ask:
        ask_tab()
    with lib:
        library_tab()
    with search:
        search_tab()


main()
