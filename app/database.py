"""SQLite storage for the paper library."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from app import config

DB_NAME = config.DB_PATH

LEGACY_TABLE = "papers_legacy_v0"

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id TEXT UNIQUE,                     -- without version; NULL for non-arXiv papers
    title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '[]',       -- JSON list of names
    abstract TEXT NOT NULL DEFAULT '',
    published TEXT,                           -- YYYY-MM-DD
    primary_category TEXT NOT NULL DEFAULT '',
    pdf_url TEXT,
    pdf_path TEXT,                            -- NULL until the PDF is downloaded
    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""

PAPER_FIELDS = ("arxiv_id", "title", "authors", "abstract",
                "published", "primary_category", "pdf_url")


def _connect():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_dict(row):
    paper = dict(row)
    paper["authors"] = json.loads(paper["authors"])
    return paper


def _move_legacy_table(conn):
    """If 'papers' has the old 4-column schema, rename it so no data is lost."""
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(papers)")]

    if not columns or "arxiv_id" in columns:
        return

    existing = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (LEGACY_TABLE,)
    ).fetchone()
    if existing:
        raise RuntimeError(
            f"'papers' has the old schema but '{LEGACY_TABLE}' already exists; "
            "resolve this by hand"
        )

    conn.execute(f"ALTER TABLE papers RENAME TO {LEGACY_TABLE}")
    print(f"Old papers table kept as '{LEGACY_TABLE}'")


def create_database(quiet=False):
    """Create the tables if needed. Safe to call any number of times."""

    config.ensure_dirs()
    Path(DB_NAME).parent.mkdir(parents=True, exist_ok=True)

    with closing(_connect()) as conn, conn:
        _move_legacy_table(conn)
        conn.execute(SCHEMA)

    if not quiet:
        print("Database Created Successfully")


def add_paper(paper):
    """Save an arXiv paper (a Paper or a dict with the same fields).

    Returns (id, created). If the arxiv_id is already saved, nothing
    changes and created is False.
    """
    data = paper.to_dict() if hasattr(paper, "to_dict") else dict(paper)

    if not data.get("arxiv_id"):
        raise ValueError("arxiv_id must not be empty")

    if not data.get("title") or not data["title"].strip():
        raise ValueError("title must not be empty")

    values = {field: data.get(field) for field in PAPER_FIELDS}
    values["authors"] = json.dumps(list(values["authors"] or []))
    values["abstract"] = values["abstract"] or ""
    values["primary_category"] = values["primary_category"] or ""

    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            f"""
            INSERT INTO papers ({", ".join(PAPER_FIELDS)})
            VALUES ({", ".join("?" for _ in PAPER_FIELDS)})
            ON CONFLICT(arxiv_id) DO NOTHING
            """,
            [values[field] for field in PAPER_FIELDS],
        )
        created = cursor.rowcount == 1

        paper_id = conn.execute(
            "SELECT id FROM papers WHERE arxiv_id = ?", (values["arxiv_id"],)
        ).fetchone()["id"]

    return paper_id, created


def get_paper(arxiv_id):
    """Return the saved paper as a dict, or None."""
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT * FROM papers WHERE arxiv_id = ?", (arxiv_id,)
        ).fetchone()

    return _row_to_dict(row) if row else None


def list_papers():
    """Return every saved paper as a dict, oldest first."""
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM papers ORDER BY id").fetchall()

    return [_row_to_dict(row) for row in rows]


def set_pdf_path(arxiv_id, pdf_path):
    """Record where a paper's PDF was saved. Raises KeyError if not saved."""
    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            "UPDATE papers SET pdf_path = ? WHERE arxiv_id = ?",
            (str(pdf_path), arxiv_id),
        )

    if cursor.rowcount == 0:
        raise KeyError(f"no saved paper with arxiv_id {arxiv_id!r}")


# ---------- original functions, kept so existing code keeps working ----------

def insert_paper(title, authors, pdf_path):
    """Save a paper without arXiv metadata. `authors` is a plain string."""

    if not title or not title.strip():
        raise ValueError("title must not be empty")

    if not pdf_path:
        raise ValueError("pdf_path must not be empty")

    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO papers (title, authors, pdf_path) VALUES (?, ?, ?)",
            (title, json.dumps([authors] if authors else []), str(pdf_path)),
        )

    print("Paper Saved")


def view_papers():
    """Return (id, title, authors, pdf_path) tuples, authors joined by ', '."""

    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT id, title, authors, pdf_path FROM papers ORDER BY id"
        ).fetchall()

    return [
        (row["id"], row["title"], ", ".join(json.loads(row["authors"])), row["pdf_path"])
        for row in rows
    ]
