import urllib.request
from pathlib import Path

import pymupdf

from app import config


def download_pdf(pdf_url, filename):
    """Download a PDF into data/pdfs/ and return its path.

    Skips the download if the file is already there.
    Raises an exception if the download fails.
    """
    if not filename.endswith(".pdf"):
        raise ValueError(f"filename must end with .pdf: {filename!r}")

    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise ValueError(f"filename must be a plain file name: {filename!r}")

    config.ensure_dirs()

    filepath = config.PDF_DIR / filename

    if filepath.exists():
        print(f"Already downloaded: {filename}")
        return filepath

    try:
        urllib.request.urlretrieve(pdf_url, filepath)
    except Exception:
        # Don't leave a half-written file behind
        filepath.unlink(missing_ok=True)
        raise

    print(f"Downloaded: {filename}")

    return filepath


def extract_text(pdf_path):
    """Return {page_number: text}, with pages numbered from 1."""

    if not Path(pdf_path).is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(pdf_path)

    page_texts = {}

    for page_num in range(len(doc)):

        page = doc.load_page(page_num)

        text = page.get_text()

        page_texts[page_num + 1] = text

    doc.close()

    return page_texts


def save_text(page_texts, filename):

    with open(filename, "w", encoding="utf-8") as file:

        for page_num, text in page_texts.items():

            file.write(f"\n===== PAGE {page_num} =====\n")

            file.write(text)

    print("Text saved successfully")


def get_pdf_stats(page_texts):

    total_pages = len(page_texts)

    total_words = 0

    for text in page_texts.values():

        total_words += len(text.split())

    return {
        "pages": total_pages,
        "words": total_words
    }


if __name__ == "__main__":
    print("PDF Downloader & Parser Module Ready")
