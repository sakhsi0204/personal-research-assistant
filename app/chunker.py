"""Split a paper's page text into overlapping, page-tagged chunks.

Chunks are built from whole sentences where possible, measured in tokens
of the embedding model (or words), and may cross a page break
(page_start..page_end records where they lie).
"""

import re
from dataclasses import dataclass

# PDFs often store "fi", "fl", ... as single ligature characters ("ﬁne-tuning"),
# which breaks keyword matching and confuses the tokenizer.
_LIGATURES = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
})

_LINE_END_HYPHEN = re.compile(r"(\w+)-\n(\w+)")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
_SENTENCE_START = re.compile(r"^[\"'(\[]*[A-Z0-9]")


@dataclass
class Chunk:
    index: int          # position within the paper, from 0
    text: str
    page_start: int
    page_end: int

    @property
    def word_count(self):
        return len(self.text.split())


def _fix_line_end_hyphens(text, vocabulary):
    """Rejoin words split across lines ("knowl-\\nedge" -> "knowledge").

    Uses the document's own words to decide: join if the joined word
    appears elsewhere, keep the hyphen if the hyphenated word does
    ("position-\\nwise" -> "position-wise"), and keep it when unsure.
    """
    def replace(match):
        left, right = match.group(1), match.group(2)
        joined = (left + right).lower()
        hyphenated = f"{left}-{right}".lower()
        if joined in vocabulary and hyphenated not in vocabulary:
            return left + right
        return f"{left}-{right}"

    return _LINE_END_HYPHEN.sub(replace, text)


def _vocabulary(page_texts):
    """Lower-cased words that appear somewhere in the document unbroken."""
    words = set()
    for text in page_texts.values():
        for line in text.splitlines():
            for word in line.split():
                words.add(word.strip(".,;:()[]\"'").lower())
    return words


def _page_words(page_texts):
    """Every word in reading order, as (word, page_number) pairs."""
    vocabulary = _vocabulary(page_texts)
    tagged = []
    for page_number in sorted(page_texts):
        text = _fix_line_end_hyphens(page_texts[page_number], vocabulary)
        tagged.extend((word, page_number) for word in text.split())
    return tagged


def _sentences(tagged_words):
    """Group (word, page) pairs into sentences."""
    sentences, current = [], []
    for position, (word, page) in enumerate(tagged_words):
        current.append((word, page))
        next_word = tagged_words[position + 1][0] if position + 1 < len(tagged_words) else None
        if next_word is None or (_SENTENCE_END.search(word) and _SENTENCE_START.match(next_word)):
            sentences.append(current)
            current = []
    return sentences


def _count_words(word):
    return 1


def _split_long(sentence, chunk_size, count):
    """Cut a sentence longer than chunk_size (tables, reference lists) into pieces.

    A single word bigger than chunk_size becomes a piece of its own.
    """
    pieces, current, current_len = [], [], 0
    for pair in sentence:
        size = count(pair[0])
        if current and current_len + size > chunk_size:
            pieces.append(current)
            current, current_len = [], 0
        current.append(pair)
        current_len += size
    if current:
        pieces.append(current)
    return pieces


def chunk_pages(page_texts, chunk_size=200, overlap=40, count_tokens=None):
    """Split {page_number: text} into a list of Chunk.

    Sizes are measured with count_tokens(word); by default every word
    counts as 1. Pass the embedding model's token counter so chunks fit
    what the model can read.

    - No chunk is larger than chunk_size.
    - Chunks end on sentence boundaries unless one sentence is larger
      than chunk_size.
    - Each chunk starts with whole sentences (up to `overlap` in size)
      from the end of the previous chunk.
    - Ligature characters (ﬁ, ﬂ, ...) are expanded to plain letters.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    count = count_tokens or _count_words
    page_texts = {page: text.translate(_LIGATURES) for page, text in page_texts.items()}

    def size_of(sentence):
        return sum(count(word) for word, _ in sentence)

    sentences = []
    for sentence in _sentences(_page_words(page_texts)):
        for piece in _split_long(sentence, chunk_size, count):
            sentences.append((piece, size_of(piece)))

    groups, current, current_len = [], [], 0

    for sentence, size in sentences:
        if current and current_len + size > chunk_size:
            groups.append([s for s, _ in current])

            # Carry whole trailing sentences (up to `overlap`) into the next chunk
            carry, carry_len = [], 0
            for previous, previous_size in reversed(current):
                if carry_len + previous_size > overlap:
                    break
                carry.insert(0, (previous, previous_size))
                carry_len += previous_size

            if carry_len + size > chunk_size:
                carry, carry_len = [], 0

            current, current_len = carry, carry_len

        current.append((sentence, size))
        current_len += size

    if current:
        groups.append([s for s, _ in current])

    chunks = []
    for index, group in enumerate(groups):
        words = [pair for sentence in group for pair in sentence]
        chunks.append(Chunk(
            index=index,
            text=" ".join(word for word, _ in words),
            page_start=words[0][1],
            page_end=words[-1][1],
        ))
    return chunks
