"""Pure helpers for the dashboard: text to show, with no Streamlit calls (so they can be unit-tested)."""

import re
from pathlib import Path

from app import summarizer

ARXIV_ABS = "https://arxiv.org/abs/"
STYLE_DIR = Path(__file__).resolve().parent / "style"
_IMPORT = re.compile(r'@import url\("\./([\w.-]+)"\);')
_TAG_LIKE = re.compile(r"<[/\w!]")
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~$])")
_CITATION = re.compile(r"(?<![`\\])\[(\d+(?:\s*,\s*\d+)*)\](?!\()")   # [3] or [1, 4], not a link


def escape(text):
    """Text shown as-is in Markdown (titles and abstracts from arXiv can contain *, _, $ ...)."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", " ".join((text or "").split()))


def short_authors(authors, keep=3):
    authors = list(authors or [])
    if len(authors) <= keep:
        return ", ".join(authors) or "Unknown authors"
    return f"{', '.join(authors[:keep])} + {len(authors) - keep} more"


def count_label(n, noun):
    return f"{n} {noun}" + ("" if n == 1 else "s")


def paper_caption(paper):
    """One line under a paper's title: authors, date, then the arXiv ID in the measured (code) face."""
    return f"{escape(short_authors(paper['authors']))}, {paper.get('published') or 'no date'}, " \
           f"arXiv `{paper['arxiv_id']}`"


def library_status(paper):
    """PDF and chunk status of a library paper, as shown in `list`."""
    if not paper.get("pdf_path"):
        return "No PDF, so it can't be searched"
    return f"PDF saved, {count_label(paper.get('chunk_count', 0), 'chunk')}"


def filter_papers(papers, text):
    """Papers whose title, authors or arXiv ID contain every word of text (case ignored)."""
    words = (text or "").lower().split()
    if not words:
        return list(papers)

    def haystack(p):
        return " ".join([p["title"], p["arxiv_id"] or "", " ".join(p["authors"])]).lower()

    return [p for p in papers if all(w in haystack(p) for w in words)]


def pages_label(pages):
    if not pages:
        return ""
    return f"(p.{pages[0]})" if len(pages) == 1 else f"(pp.{', '.join(map(str, pages))})"


def summary_markdown(summary):
    """A Summary as Markdown: one heading per section, one bullet per point with its pages."""
    lines = []
    for name in summarizer.SECTIONS:
        lines.append(f"**{summarizer.SECTION_TITLES[name]}**")
        points = summary.sections.get(name, [])
        if not points:
            lines.append("- The paper doesn't state any." if name == "limitations" else "- (none)")
        for point in points:
            lines.append(f"- {escape(point['text'])} {pages_label(point['pages'])}".rstrip())
        lines.append("")
    return "\n".join(lines).rstrip()


def answer_notes(answer, rewrite_used):
    """Warnings and tips to show under an answer: [(kind, text)], kind is 'warning' or 'info'."""
    notes = []
    if answer.invalid_citations:
        numbers = ", ".join(f"[{n}]" for n in answer.invalid_citations)
        notes.append(("warning", f"The answer cites {numbers}, which "
                                 f"{'is' if len(answer.invalid_citations) == 1 else 'are'} not among the "
                                 f"{len(answer.sources)} passages it was given. Treat those claims with care."))
    if answer.uncited:
        notes.append(("warning", "The answer cites no passages, so it can't be checked."))
    if answer.uncovered_papers:
        notes.append(("info", f"No cited passage from {', '.join(answer.uncovered_papers)}: "
                              "its passages may not address the question (see the passages below)."))
    if answer.truncated:
        notes.append(("info", "The answer was cut off because it hit the length limit."))
    if not answer.sources:
        notes.append(("info", "No passages matched. Add papers in the Search tab."))
    elif answer.not_found:
        tip = ("The search may have missed the right passage, often because the question's "
               "wording differs from the paper's.")
        if not rewrite_used:
            tip += " Try again with **Rewrite the search** on: Gemini turns the question into search " \
                   "queries using the papers' abstracts."
        tip += " Or rephrase it in the paper's own terms, or use more passages."
        notes.append(("info", tip))
    if answer.rewrite_error:
        notes.append(("info", "Couldn't rewrite the question for search, so it was searched as typed "
                              f"({answer.rewrite_error.splitlines()[0]})."))
    return notes


def mark_citations(text):
    """Set the answer's [n] citations in the measured face, so they read as pointers into the sources."""
    return _CITATION.sub(lambda m: f"`[{m.group(1)}]`", text or "")


def source_label(source, cited):
    label = f"[{source.number}] {source.title}, {source.pages}, arXiv {source.arxiv_id}"
    return label if cited else label + ", not cited"


def stylesheet():
    """style/console.css with its @imports inlined, since a <style> tag can't resolve a relative @import."""
    css = _IMPORT.sub(lambda m: (STYLE_DIR / m.group(1)).read_text(), (STYLE_DIR / "console.css").read_text())
    # st.html sanitizes with DOMPurify, which silently drops a <style> whose text looks like markup.
    if _TAG_LIKE.search(css):
        raise ValueError("The dashboard stylesheet contains '<' before a letter, so Streamlit would drop it.")
    return css
