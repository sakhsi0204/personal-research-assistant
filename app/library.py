"""Library operations: fetch from arXiv, save, download, chunk and embed."""

from pathlib import Path

from app import arxiv_client, chunker, cleaner, config, database
from app.document_handler import download_pdf, extract_text
from app.embeddings import get_embedder
from app.reranker import get_reranker


def pdf_filename(arxiv_id):
    """1706.03762 -> 1706.03762.pdf, hep-th/9901001 -> hep-th_9901001.pdf"""
    return arxiv_id.replace("/", "_") + ".pdf"


def to_stored_path(path):
    """Store paths relative to the project root when possible."""
    path = Path(path)
    try:
        return str(path.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_pdf_path(stored):
    """Turn a stored pdf_path back into a usable absolute Path."""
    path = Path(stored)
    return path if path.is_absolute() else config.PROJECT_ROOT / path


def add_from_arxiv(arxiv_id, download=True, client=None):
    """Add a paper to the library by arXiv ID (or URL) and return its row.

    Safe to call again: an already-saved paper is not fetched or saved
    twice, its PDF is only downloaded if it is missing, and it is only
    chunked and embedded if it has no chunks yet. If the download fails, the paper
    stays saved without a PDF, the error is raised, and calling this
    again retries the download. The returned row includes chunk_count.
    """
    database.create_database(quiet=True)

    arxiv_id = arxiv_client.normalize_arxiv_id(arxiv_id)

    if database.get_paper(arxiv_id) is None:
        paper = arxiv_client.get_paper(arxiv_id, client=client)
        if paper is None:
            raise LookupError(f"arXiv has no paper with ID {arxiv_id}")
        database.add_paper(paper)

    row = database.get_paper(arxiv_id)

    has_pdf = row["pdf_path"] and resolve_pdf_path(row["pdf_path"]).is_file()

    if download and not has_pdf:
        path = download_pdf(row["pdf_url"], pdf_filename(arxiv_id))
        database.set_pdf_path(arxiv_id, to_stored_path(path))
        row = database.get_paper(arxiv_id)
        has_pdf = True

    if has_pdf and database.count_chunks(row["id"]) == 0:
        chunk_paper(arxiv_id)
    else:
        embed_missing(row["id"])   # e.g. chunks saved before embeddings existed

    row["chunk_count"] = database.count_chunks(row["id"])
    return row


def chunk_token_limit():
    """Largest chunk (in tokens) that every model reading chunks can take whole.

    That's the embedding model's limit and, if reranking is on, the room
    the reranker has left after the question. Returns (limit, reason).
    """
    embedder = get_embedder()
    limit, reason = embedder.max_tokens, f"the embedding model reads {embedder.max_tokens} tokens"

    reranker = get_reranker()
    if reranker is not None and reranker.max_chunk_tokens < limit:
        limit = reranker.max_chunk_tokens
        reason = (f"the reranker reads {reranker.max_tokens} tokens for question + chunk, "
                  f"leaving {limit} for the chunk")
    return limit, reason


def count_chunk_tokens(word):
    """Tokens a word takes in the models that read chunks (the larger count)."""
    count = get_embedder().count_tokens(word)
    reranker = get_reranker()
    if reranker is not None:
        count = max(count, reranker.count_tokens(word))
    return count


def chunk_settings(chunk_size=None, overlap=None):
    """Return (chunk_size, overlap) in tokens for the current models.

    Each value is, in order: the argument, the CHUNK_SIZE / CHUNK_OVERLAP
    setting, or "auto". Auto chunk size is the largest chunk every model
    can read whole (see chunk_token_limit, at most AUTO_CHUNK_CEILING);
    auto overlap is AUTO_OVERLAP_RATIO of the chunk size. Raises
    ValueError for sizes the models can't read.
    """
    limit, reason = chunk_token_limit()

    if chunk_size is None:
        chunk_size = config.CHUNK_SIZE
    if chunk_size is None:
        chunk_size = min(limit, config.AUTO_CHUNK_CEILING)

    if chunk_size > limit:
        raise ValueError(f"chunk_size {chunk_size} is too large: {reason}")

    if overlap is None:
        overlap = config.CHUNK_OVERLAP
    if overlap is None:
        overlap = int(chunk_size * config.AUTO_OVERLAP_RATIO)

    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap must be at least 0 and smaller than chunk_size ({chunk_size})")

    return chunk_size, overlap


# If cleaning removes more than this share of a paper's text, something
# unusual happened (odd layout); the raw text is chunked instead.
MAX_CLEANED_SHARE = 0.6


def chunk_paper(arxiv_id, chunk_size=None, overlap=None, clean=True):
    """(Re)build a saved paper's chunks and their embeddings. Returns the chunk count.

    Chunk sizes are measured in model tokens; see chunk_settings() for
    how defaults are chosen. clean removes page headers/footers, front
    matter and the reference list first (see cleaner.py).
    Raises KeyError if the paper isn't saved, FileNotFoundError if it has
    no PDF, and ValueError if the PDF can't be read, has no text (e.g. a
    scanned PDF) or the chunk settings don't fit the model.
    """
    row = database.get_paper(arxiv_id)
    if row is None:
        raise KeyError(f"no saved paper with arxiv_id {arxiv_id!r}")

    if not row["pdf_path"] or not resolve_pdf_path(row["pdf_path"]).is_file():
        raise FileNotFoundError(f"{arxiv_id} has no downloaded PDF")

    chunk_size, overlap = chunk_settings(chunk_size, overlap)

    try:
        pages = extract_text(resolve_pdf_path(row["pdf_path"]))
    except RuntimeError as error:          # PyMuPDF's error for broken files
        raise ValueError(f"could not read the PDF for {arxiv_id}: {error}") from error

    if clean:
        cleaned, _ = cleaner.clean_pages(pages, title=row["title"])
        before = sum(len(text) for text in pages.values())
        after = sum(len(text) for text in cleaned.values())
        if before and after >= (1 - MAX_CLEANED_SHARE) * before:
            pages = cleaned

    chunks = chunker.chunk_pages(
        pages,
        chunk_size=chunk_size,
        overlap=overlap,
        count_tokens=count_chunk_tokens,
    )
    if not chunks:
        raise ValueError(f"no text found in the PDF for {arxiv_id} (scanned PDF?)")

    database.replace_chunks(row["id"], chunks)   # old embeddings go with old chunks
    embed_missing(row["id"])
    return len(chunks)


def embed_missing(paper_id=None, batch_size=64):
    """Embed every chunk (of one paper, or all) that has no embedding yet.

    Chunks too long for the current models (e.g. made for a model that
    reads more) would be cut off, so their papers are re-chunked to fit
    instead. Returns how many chunks were embedded.
    """
    embedder = get_embedder()
    missing = database.chunks_missing_embeddings(embedder.model_name, paper_id)

    limit, _ = chunk_token_limit()
    too_long = [chunk for chunk in missing
                if sum(count_chunk_tokens(word) for word in chunk["text"].split()) > limit]
    if too_long:
        rechunked = 0
        for paper_id_to_fix in {chunk["paper_id"] for chunk in too_long}:
            paper = database.get_paper_by_id(paper_id_to_fix)
            rechunked += chunk_paper(paper["arxiv_id"])   # embeds the new chunks too
        missing = database.chunks_missing_embeddings(embedder.model_name, paper_id)
        return rechunked + embed_missing(paper_id, batch_size) if missing else rechunked

    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        vectors = embedder.encode([chunk["text"] for chunk in batch])
        database.save_embeddings(embedder.model_name, [chunk["id"] for chunk in batch], vectors)

    return len(missing)


def remove_paper(arxiv_id, delete_pdf=True):
    """Remove a paper from the library. Returns what was removed.

    Its chunks, embeddings and summary go with it (the search indexes notice
    the change and rebuild). The PDF is deleted too, unless delete_pdf is
    False, but only if it is inside the library's PDF folder and no other
    paper uses it: a PDF stored anywhere else is never touched.
    Raises KeyError if the paper isn't in the library.
    """
    row = database.get_paper(arxiv_id)
    if row is None:
        raise KeyError(f"{arxiv_id} is not in your library")
    removed = {"arxiv_id": arxiv_id, "title": row["title"],
               "chunks": database.count_chunks(row["id"]),
               "summary": database.get_summary(row["id"]) is not None,
               "pdf_deleted": None, "pdf_kept": None}

    pdf = resolve_pdf_path(row["pdf_path"]) if row["pdf_path"] else None
    shared = pdf is not None and any(
        other["arxiv_id"] != arxiv_id and other["pdf_path"]
        and resolve_pdf_path(other["pdf_path"]).resolve() == pdf.resolve()
        for other in database.list_papers())

    database.delete_paper(arxiv_id)       # the paper is gone even if the file can't be deleted

    if pdf is not None and pdf.exists():
        if not delete_pdf:
            removed["pdf_kept"] = "kept as asked"
        elif pdf.resolve().parent != Path(config.PDF_DIR).resolve():
            removed["pdf_kept"] = "outside the library's PDF folder"
        elif shared:
            removed["pdf_kept"] = "another paper uses it"
        else:
            try:
                pdf.unlink()
                removed["pdf_deleted"] = pdf
            except OSError as error:
                removed["pdf_kept"] = f"could not delete it: {error}"
    return removed
