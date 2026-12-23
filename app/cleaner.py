"""Remove text that isn't part of a paper's content before it is chunked.

Three kinds of noise, measured in the library before this step: 26% of
chunks looked like reference lists or author blocks, and they took 22% of
the places in top-5 search results.

1. Running headers/footers: page numbers, "Preprint", a journal name...
   lines repeated near the top or bottom of most pages.
2. Front matter on page 1: author names, affiliations, emails and
   copyright/permission notices before the "Abstract" heading. The title
   is put back (from the paper's arXiv record): it tells search what the
   first passage is about, and removing it measurably hurt reranking.
3. The reference list: from a "References" heading to the last entry.
   Appendices often follow it and are kept.

Everything works on {page_number: text} and keeps page numbers, so
citations still point to the right page. When unsure, text is kept:
a paper with no "Abstract" or "References" heading is left as it is.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

_EDGE_LINES = 3                 # header/footer zone: first and last lines of a page
_REPEAT_SHARE = 0.5             # repeated on at least half the pages -> header/footer
_MIN_PAGES_FOR_REPEATS = 4
_MAX_HEADER_WORDS = 12

_ABSTRACT = re.compile(r"^\s*abstract\b\s*[.:—–-]?\s*", re.IGNORECASE)
_REFERENCES = re.compile(r"^\s*(?:\d+\.?\s+)?(references|bibliography|literature cited)\s*$",
                         re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")
_EMAIL = re.compile(r"\S+@\S+\.\w+")
_NUMBERED_ENTRY = re.compile(r"^\s*\[(\d{1,3})\]\s")
_REFS_END_GAP = 600             # characters with no year after the last reference entry
# A References heading this early is probably a table-of-contents entry. Not a
# fraction like 30%: some papers' appendices are longer than the paper itself.
_REFS_MIN_POSITION = 0.1
_REFS_MIN_PAGE_OFFSET = 2       # not on the first two pages


@dataclass
class CleanReport:
    header_lines: int = 0               # header/footer lines removed
    front_matter_lines: int = 0
    reference_lines: int = 0
    reference_pages: tuple = ()         # (first, last) page of the removed list, or ()
    removed_patterns: list = field(default_factory=list)   # the repeated lines, normalized

    @property
    def total_lines(self):
        return self.header_lines + self.front_matter_lines + self.reference_lines


def _normalize(line):
    """Header lines differ only by page number: "Page 3 of 9" == "Page 7 of 9"."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _remove_headers(pages, report):
    if len(pages) < _MIN_PAGES_FOR_REPEATS:
        return pages
    seen = Counter()
    for text in pages.values():
        lines = [l for l in text.splitlines() if l.strip()]
        edge = lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]
        seen.update({_normalize(l) for l in edge})
    repeated = {norm for norm, count in seen.items()
                if count >= _REPEAT_SHARE * len(pages)
                and len(norm.split()) <= _MAX_HEADER_WORDS}
    report.removed_patterns = sorted(repeated)

    cleaned = {}
    for number, text in pages.items():
        lines = text.splitlines()
        content = [i for i, l in enumerate(lines) if l.strip()]
        edge = set(content[:_EDGE_LINES] + content[-_EDGE_LINES:])
        kept = []
        for i, line in enumerate(lines):
            if i in edge and _normalize(line) in repeated:
                report.header_lines += 1
            else:
                kept.append(line)
        cleaned[number] = "\n".join(kept)
    return cleaned


def _remove_front_matter(pages, report, title=None):
    first = min(pages)
    lines = pages[first].splitlines()
    heading = next((i for i, l in enumerate(lines) if _ABSTRACT.match(l)), None)
    if heading is None:
        # No Abstract heading: only drop lines that are just email addresses
        kept = [l for l in lines if not (_EMAIL.search(l) and len(l.split()) <= 3)]
        report.front_matter_lines += len(lines) - len(kept)
    else:
        kept = lines[heading:]
        report.front_matter_lines += heading
        if title and title.strip():
            kept = [" ".join(title.split())] + kept
    pages = dict(pages)
    pages[first] = "\n".join(kept)
    return pages


def _remove_references(pages, report):
    lines = [(number, line) for number, text in pages.items() for line in text.splitlines()]
    if not lines:
        return pages
    first_page = min(pages)
    start = None
    for i, (number, line) in enumerate(lines):
        if (_REFERENCES.match(line) and i >= _REFS_MIN_POSITION * len(lines)
                and number >= first_page + _REFS_MIN_PAGE_OFFSET):
            start = i
            break
    if start is None:
        return pages

    end = _numbered_references_end(lines, start)
    if end is None:
        end = _author_year_references_end(lines, start)
    end = _finish_entry(lines, end)

    report.reference_lines = end - start + 1
    report.reference_pages = (lines[start][0], lines[end][0])
    kept = {number: [] for number in pages}
    for i, (number, line) in enumerate(lines):
        if not start <= i <= end:
            kept[number].append(line)
    return {number: "\n".join(kept[number]) for number in pages}


_VENUE = re.compile(r"^\s*(In\s|URL\s|https?:|doi|arXiv|Proceedings|Journal|Transactions|"
                    r"Advances in|Conference|Workshop|Springer|[A-Z][a-z]+ (Press|Publishing))")


def _finish_entry(lines, end, max_extra=3):
    """Take the rest of the last entry: a line cut mid-sentence ("... A
    study in length") continues on the next line, and the venue or link
    often follows the year ("In Advances in Neural ..."). Headings like
    "A" or "PROOFS" are too short and don't look like venues."""
    extra = 0
    while extra < max_extra and end + 1 < len(lines):
        current, following = lines[end][1].rstrip(), lines[end + 1][1]
        cut_off = not current.endswith(".") and len(following.split()) >= 4
        if not (cut_off or _VENUE.match(following)):
            break
        end += 1
        extra += 1
    return end


def _numbered_references_end(lines, start):
    """For "[1] ... [2] ..." lists: the line with the last entry's year.

    Returns None if the list isn't numbered from [1] in order.
    """
    expected, last_entry = 1, None
    for i in range(start + 1, len(lines)):
        match = _NUMBERED_ENTRY.match(lines[i][1])
        if match and int(match.group(1)) == expected:
            last_entry, expected = i, expected + 1
    if last_entry is None or expected <= 3:          # fewer than 3 entries: not a real list
        return None
    # The last entry runs until its year, a few lines on at most
    for i in range(last_entry, min(last_entry + 15, len(lines))):
        if _YEAR.search(lines[i][1]):
            end = i
            # the entry may continue after the year ("URL ...", "doi: ...")
            while (end + 1 < len(lines) and len(lines[end + 1][1].split()) <= 4
                   and re.search(r"https?:|doi|\d{4}\.\d{4,5}|^//", lines[end + 1][1])):
                end += 1
            return end
    return last_entry


def _author_year_references_end(lines, start):
    """For author-year lists: the last line with a year that is followed by a
    long stretch with no year at all (the appendix, or the end of the paper)."""
    for i in range(start + 1, len(lines)):
        if _YEAR.search(lines[i][1]):
            ahead, j = [], i + 1
            while sum(len(a) for a in ahead) < _REFS_END_GAP and j < len(lines):
                ahead.append(lines[j][1])
                j += 1
            if sum(len(a) for a in ahead) >= _REFS_END_GAP and not _YEAR.search(" ".join(ahead)):
                return i
    return len(lines) - 1                     # the list runs to the end of the paper


def clean_pages(page_texts, title=None):
    """Return (cleaned {page: text}, CleanReport). Pages are never dropped,
    though a page may become empty (e.g. one that held only references).
    title, if given, replaces the removed front matter on page 1."""
    if not page_texts:
        return {}, CleanReport()
    report = CleanReport()
    pages = {number: text or "" for number, text in page_texts.items()}
    pages = _remove_headers(pages, report)        # first, so "Preprint" can't hide the Abstract heading
    pages = _remove_front_matter(pages, report, title)
    pages = _remove_references(pages, report)
    assert set(pages) == set(page_texts), "cleaning must keep every page number"
    return pages, report
