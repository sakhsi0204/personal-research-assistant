import re

import pytest

from app import config
from app.chunker import Chunk, chunk_pages
from app.document_handler import extract_text

SENTENCE_END = re.compile(r"[.!?]$")


def make_doc(sentence_lengths, sentences_per_page=4):
    """Build {page: text} from sentences of the given lengths.

    Every word is unique (w0, w1, ...), so word order can be checked exactly.
    Returns (pages, all_words_in_order).
    """
    pages, words, counter = {}, [], 0
    for i, length in enumerate(sentence_lengths):
        sentence = []
        for j in range(length):
            token = f"W{counter}" if j == 0 else f"w{counter}"
            counter += 1
            sentence.append(token)
        sentence[-1] += "."
        words.extend(sentence)
        page = i // sentences_per_page + 1
        pages[page] = (pages.get(page, "") + " ".join(sentence) + "\n")
    return pages, words


def merge_chunks(chunks):
    """Undo the overlap: rebuild the full word sequence from the chunks."""
    merged = chunks[0].text.split()
    for chunk in chunks[1:]:
        words = chunk.text.split()
        shared = 0
        for n in range(min(len(merged), len(words)), 0, -1):
            if merged[-n:] == words[:n]:
                shared = n
                break
        merged.extend(words[shared:])
    return merged


# ---------- basics ----------

def test_empty_document_gives_no_chunks():
    assert chunk_pages({}) == []


def test_blank_pages_give_no_chunks():
    assert chunk_pages({1: "", 2: "   \n  "}) == []


def test_short_document_is_one_chunk():
    chunks = chunk_pages({1: "One sentence here. Another one."})
    assert chunks == [Chunk(index=0, text="One sentence here. Another one.", page_start=1, page_end=1)]


def test_word_count_property():
    assert Chunk(0, "a b c", 1, 1).word_count == 3


def test_indices_count_up_from_zero():
    pages, _ = make_doc([30] * 20)
    chunks = chunk_pages(pages, chunk_size=100, overlap=20)
    assert [c.index for c in chunks] == list(range(len(chunks)))


# ---------- size, boundaries, overlap ----------

@pytest.mark.parametrize("chunk_size, overlap", [(50, 0), (100, 20), (200, 40), (60, 59)])
def test_no_chunk_is_larger_than_chunk_size(chunk_size, overlap):
    pages, _ = make_doc([5, 40, 12, 33, 7, 25, 18, 9, 45, 3] * 4)
    for chunk in chunk_pages(pages, chunk_size=chunk_size, overlap=overlap):
        assert chunk.word_count <= chunk_size


def test_chunks_end_on_sentence_boundaries():
    pages, _ = make_doc([5, 40, 12, 33, 7, 25, 18, 9] * 4)
    for chunk in chunk_pages(pages, chunk_size=100, overlap=20):
        assert SENTENCE_END.search(chunk.text)


@pytest.mark.parametrize("overlap", [0, 10, 40])
def test_no_words_lost_or_reordered(overlap):
    pages, words = make_doc([5, 40, 12, 33, 7, 25, 18, 9, 45, 3] * 4)
    chunks = chunk_pages(pages, chunk_size=100, overlap=overlap)
    assert merge_chunks(chunks) == words


def test_overlap_repeats_whole_trailing_sentences():
    pages, _ = make_doc([10] * 12)  # 10-word sentences
    chunks = chunk_pages(pages, chunk_size=50, overlap=25)
    for previous, current in zip(chunks, chunks[1:]):
        # 25 words of overlap allowed -> 2 whole sentences (20 words) carried over
        assert current.text.split()[:20] == previous.text.split()[-20:]
        assert current.text.split()[20][0].isupper()  # carried part ends on a sentence


def test_zero_overlap_shares_nothing():
    pages, _ = make_doc([10] * 12)
    chunks = chunk_pages(pages, chunk_size=50, overlap=0)
    seen = set()
    for chunk in chunks:
        words = set(chunk.text.split())
        assert not words & seen
        seen |= words


def test_sentence_longer_than_chunk_size_is_split():
    pages, words = make_doc([250])
    chunks = chunk_pages(pages, chunk_size=100, overlap=0)
    assert [c.word_count for c in chunks] == [100, 100, 50]
    assert merge_chunks(chunks) == words


@pytest.mark.parametrize("chunk_size, overlap", [(0, 0), (-5, 0), (100, 100), (100, -1), (100, 150)])
def test_invalid_settings_raise(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_pages({1: "Text."}, chunk_size=chunk_size, overlap=overlap)


# ---------- page numbers ----------

def test_chunks_record_their_pages():
    pages = {1: "Alpha one. Beta two.", 2: "Gamma three. Delta four.", 3: "Epsilon five."}
    chunks = chunk_pages(pages, chunk_size=4, overlap=0)
    assert [(c.text, c.page_start, c.page_end) for c in chunks] == [
        ("Alpha one. Beta two.", 1, 1),
        ("Gamma three. Delta four.", 2, 2),
        ("Epsilon five.", 3, 3),
    ]


def test_sentence_across_a_page_break_gets_a_page_range():
    pages = {1: "Start here. This sentence continues", 2: "on the next page. End."}
    chunks = chunk_pages(pages, chunk_size=100, overlap=0)
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_pages_are_read_in_page_order():
    chunks = chunk_pages({2: "Second page.", 1: "First page."})
    assert chunks[0].text == "First page. Second page."


def test_skipped_page_numbers_are_kept():
    chunks = chunk_pages({1: "Page one.", 3: "Page three."}, chunk_size=2, overlap=0)
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (3, 3)]


# ---------- line-end hyphens ----------

def test_word_split_across_lines_is_rejoined():
    text = "We use knowl-\nedge here. Knowledge matters."
    assert "knowledge here" in chunk_pages({1: text})[0].text


def test_real_compound_word_keeps_its_hyphen():
    text = "A position-\nwise layer. Each position-wise network is small."
    assert "A position-wise layer" in chunk_pages({1: text})[0].text


def test_unknown_split_keeps_the_hyphen():
    text = "This is sur-\nprising to us."
    assert "sur-prising" in chunk_pages({1: text})[0].text


def test_line_breaks_become_spaces():
    assert chunk_pages({1: "Line one\ncontinues here."})[0].text == "Line one continues here."


# ---------- the real paper, if downloaded ----------

REAL_PDF = config.PDF_DIR / "1706.03762.pdf"   # Attention Is All You Need, once added to the library


@pytest.mark.real_pdf
@pytest.mark.skipif(not REAL_PDF.exists(), reason="real paper not downloaded")
def test_real_paper_chunks():
    pages = extract_text(REAL_PDF)
    chunks = chunk_pages(pages, chunk_size=200, overlap=40)

    assert 25 <= len(chunks) <= 60
    assert all(c.word_count <= 200 for c in chunks)
    assert all(1 <= c.page_start <= c.page_end <= 15 for c in chunks)

    scaled = [c for c in chunks if "Scaled Dot-Product Attention" in c.text]
    assert scaled and min(c.page_start for c in scaled) <= 4 <= max(c.page_end for c in scaled)

    text = " ".join(c.text for c in chunks)
    assert "transduc-tion" not in text and "transduction" in text


# ---------- measuring size in tokens ----------

def char_tokens(word):
    """A stand-in tokenizer: one token per 3 characters."""
    return max(1, len(word) // 3)


def test_token_counter_limits_chunk_size():
    pages, words = make_doc([5, 40, 12, 33, 7, 25, 18, 9, 45, 3] * 4)
    chunks = chunk_pages(pages, chunk_size=60, overlap=15, count_tokens=char_tokens)
    for chunk in chunks:
        assert sum(char_tokens(w) for w in chunk.text.split()) <= 60
    assert merge_chunks(chunks) == words


def test_token_counter_gives_smaller_chunks_than_word_count():
    pages, _ = make_doc([10] * 20)
    by_words = chunk_pages(pages, chunk_size=50, overlap=0)
    by_tokens = chunk_pages(pages, chunk_size=50, overlap=0, count_tokens=lambda w: 2)
    assert len(by_tokens) > len(by_words)
    assert all(c.word_count <= 25 for c in by_tokens)


def test_long_sentence_split_by_tokens():
    pages, words = make_doc([30])
    chunks = chunk_pages(pages, chunk_size=20, overlap=0, count_tokens=lambda w: 2)
    assert [c.word_count for c in chunks] == [10, 10, 10]
    assert merge_chunks(chunks) == words


def test_single_word_bigger_than_chunk_size_stands_alone():
    chunks = chunk_pages({1: "Small words then Supercalifragilistic end."},
                         chunk_size=3, overlap=0, count_tokens=len)
    assert any(c.text == "Supercalifragilistic" for c in chunks)


# ---------- ligatures ----------

def test_ligatures_become_plain_letters():
    text = "We \ufb01ne-tune the e\ufb00ective \ufb02ow and the o\ufb03ce sta\ufb04."
    assert chunk_pages({1: text})[0].text == "We fine-tune the effective flow and the office staffl."


def test_ligature_inside_line_break_hyphen_is_rejoined():
    text = "We use de\ufb01-\nnitions here. Definitions matter."
    assert "definitions here" in chunk_pages({1: text})[0].text


def test_math_symbols_are_left_alone():
    assert chunk_pages({1: "The loss ℓ uses ϵ and µ."})[0].text == "The loss ℓ uses ϵ and µ."
