import pytest

from app.cleaner import clean_pages

PROSE = ("The model uses attention to relate positions in a sequence and is trained "
         "with a standard objective on a large corpus of text without any recurrence. ")


def body(n, words=6):
    """A few lines of ordinary prose (no years)."""
    return "\n".join(f"Paragraph {n} line {i}: {PROSE}" for i in range(words))


def paper(pages_body, header=None, numbers=True):
    """{page: text} with an optional running header and page-number footer."""
    pages = {}
    for n, text in pages_body.items():
        lines = ([header] if header else []) + text.splitlines() + ([str(n)] if numbers else [])
        pages[n] = "\n".join(lines)
    return pages


NUMBERED_REFS = "\n".join(
    f"[{i}] Author{i} Name, Other Person. A title about topic {i}. In Proceedings, 20{10 + i % 10}."
    for i in range(1, 13))

AUTHOR_YEAR_REFS = "\n".join(
    f"Surname{i}, First and Second Person. 20{10 + i % 10}. A title about topic {i}.\nIn Conference on Things."
    for i in range(1, 13))

FRONT = ("Permission is granted to reproduce the figures.\nA Great Paper Title\n"
         "Jane Doe\nSome University\njane@uni.edu\nJohn Roe\njohn@lab.org\nAbstract\n"
         "We study things carefully.")


def standard_paper(refs=NUMBERED_REFS, appendix=True, header="Preprint"):
    pages = {1: FRONT + "\n" + body(1)}
    for n in range(2, 8):
        pages[n] = body(n)
    pages[8] = body(8, 3) + "\nReferences\n" + refs
    if appendix:
        pages[9] = "A Proofs\n" + body(9)
        pages[10] = body(10)
    return paper(pages, header=header)


# ---- headers and footers --------------------------------------------------------

def test_removes_running_header_and_page_numbers():
    cleaned, report = clean_pages(standard_paper())
    for n, text in cleaned.items():
        lines = text.splitlines()
        assert "Preprint" not in lines
        assert str(n) not in lines
    assert "preprint" in report.removed_patterns and "#" in report.removed_patterns


def test_header_text_in_the_middle_of_a_page_is_kept():
    pages = standard_paper()
    pages[3] = pages[3].replace("Paragraph 3 line 2", "Preprint\nParagraph 3 line 2")
    cleaned, _ = clean_pages(pages)
    assert "Preprint" in cleaned[3].splitlines()


def test_short_documents_keep_their_edges():
    pages = {1: "Title\nAbstract\ntext 1\n1", 2: "Title\nmore text\n2"}
    cleaned, report = clean_pages(pages)
    assert report.header_lines == 0
    assert "Title" in cleaned[2]


def test_long_repeated_lines_are_not_treated_as_headers():
    sentence = "This exact sentence of more than twelve words is repeated at the top of every page."
    pages = paper({n: body(n) for n in range(1, 7)}, header=sentence)
    cleaned, _ = clean_pages(pages)
    assert all(sentence in text for text in cleaned.values())


# ---- front matter ------------------------------------------------------------------

def test_removes_front_matter_before_abstract():
    cleaned, report = clean_pages(standard_paper())
    first = cleaned[1]
    assert first.startswith("Abstract")
    for gone in ("jane@uni.edu", "Some University", "Permission is granted", "Jane Doe"):
        assert gone not in first
    assert "We study things carefully." in first
    assert report.front_matter_lines >= 7


def test_abstract_heading_is_found_under_a_running_header():
    cleaned, _ = clean_pages(standard_paper(header="Preprint"))
    assert cleaned[1].startswith("Abstract")


def test_without_abstract_heading_only_email_lines_go():
    pages = standard_paper()
    pages[1] = pages[1].replace("Abstract\n", "")
    cleaned, _ = clean_pages(pages)
    assert "jane@uni.edu" not in cleaned[1]
    assert "Jane Doe" in cleaned[1] and "Some University" in cleaned[1]


def test_abstract_on_later_page_is_not_used():
    pages = standard_paper()
    pages[1] = pages[1].replace("Abstract\n", "")
    pages[3] = "Abstract\n" + pages[3]
    cleaned, _ = clean_pages(pages)
    assert "Paragraph 1 line 0" in cleaned[1]


# ---- references ----------------------------------------------------------------------

@pytest.mark.parametrize("refs", [NUMBERED_REFS, AUTHOR_YEAR_REFS], ids=["numbered", "author-year"])
def test_removes_reference_list_and_keeps_appendix(refs):
    cleaned, report = clean_pages(standard_paper(refs=refs))
    everything = "\n".join(cleaned.values())
    assert "References" not in everything
    assert "topic 1." not in everything and "topic 12." not in everything
    assert "In Conference on Things" not in everything
    assert "A Proofs" in cleaned[9] and "Paragraph 10 line 5" in cleaned[10]
    assert "Paragraph 8 line 2" in cleaned[8]                 # text before the heading stays
    assert report.reference_pages == (8, 8)


def test_numbered_list_end_is_not_fooled_by_a_year_in_the_appendix():
    pages = standard_paper()
    pages[9] = "A Visualizations\nmany states passed new laws since 2009 making voting harder\n" + body(9)
    cleaned, _ = clean_pages(pages)
    assert "since 2009" in cleaned[9]


def test_references_at_the_end_of_the_paper_are_removed_to_the_end():
    cleaned, report = clean_pages(standard_paper(appendix=False))
    assert "topic 12" not in cleaned[8]
    assert report.reference_pages == (8, 8)


def test_references_spanning_pages():
    pages = standard_paper()
    first, second = NUMBERED_REFS.split("[7]")
    pages[8] = body(8, 3) + "\nReferences\n" + first
    pages[9] = "[7]" + second + "\nA Proofs\n" + body(9)
    cleaned, report = clean_pages(pages)
    assert report.reference_pages == (8, 9)
    assert "topic 7" not in cleaned[9] and "A Proofs" in cleaned[9]


def test_url_continuation_of_last_entry_is_removed():
    refs = NUMBERED_REFS + "\nURL https://example.org/paper12."
    cleaned, _ = clean_pages(standard_paper(refs=refs))
    assert "example.org" not in "\n".join(cleaned.values())


def test_references_heading_in_contents_near_the_start_is_ignored():
    pages = standard_paper()
    pages[2] = "Contents\nIntroduction\nReferences\n" + pages[2]
    cleaned, report = clean_pages(pages)
    assert "Paragraph 2 line 0" in cleaned[2]
    assert report.reference_pages == (8, 8)


def test_word_references_in_a_sentence_is_not_a_heading():
    pages = standard_paper(refs=NUMBERED_REFS)
    pages[5] = pages[5] + "\nSee the references for details on the method in 2019."
    cleaned, _ = clean_pages(pages)
    assert "See the references" in cleaned[5]


def test_no_references_heading_leaves_text():
    pages = paper({n: body(n) for n in range(1, 7)})
    cleaned, report = clean_pages(pages)
    assert report.reference_lines == 0 and report.reference_pages == ()
    assert all(f"Paragraph {n} line 5" in cleaned[n] for n in range(1, 7))


# ---- general ---------------------------------------------------------------------------

def test_every_page_number_is_kept():
    pages = standard_paper()
    cleaned, _ = clean_pages(pages)
    assert set(cleaned) == set(pages)


def test_empty_input():
    assert clean_pages({}) == ({}, clean_pages({})[1])
    cleaned, report = clean_pages({1: "", 2: None})
    assert cleaned == {1: "", 2: ""} and report.total_lines == 0


def test_cleaning_is_idempotent():
    once, _ = clean_pages(standard_paper())
    twice, report = clean_pages(once)
    assert twice == once
    assert report.reference_lines == 0


def test_title_replaces_front_matter():
    cleaned, _ = clean_pages(standard_paper(), title="A Great\n  Paper Title")
    lines = cleaned[1].splitlines()
    assert lines[0] == "A Great Paper Title" and lines[1] == "Abstract"
    assert "jane@uni.edu" not in cleaned[1]


def test_title_not_added_when_there_is_no_abstract_heading():
    pages = standard_paper()
    pages[1] = pages[1].replace("Abstract\n", "")
    cleaned, _ = clean_pages(pages, title="Injected Title")
    assert "Injected Title" not in cleaned[1]           # nothing was removed, so nothing replaced
