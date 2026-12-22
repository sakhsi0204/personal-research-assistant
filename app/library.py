"""Library operations that combine arXiv, the database and PDF downloads."""

from pathlib import Path

from app import arxiv_client, config, database
from app.document_handler import download_pdf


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
    twice, and its PDF is only downloaded if it is missing. If the
    download fails, the paper stays saved without a PDF, the error is
    raised, and calling this again retries the download.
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

    return row
