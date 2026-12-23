"""SQLite storage for the paper library."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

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

CHUNKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,             -- order within the paper, from 0
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    text TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    UNIQUE(paper_id, chunk_index)
)
"""

EMBEDDINGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings(
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    model TEXT NOT NULL,                      -- embedding model name
    vector BLOB NOT NULL,                     -- float32 array
    PRIMARY KEY (chunk_id, model)
)
"""

PAPER_FIELDS = ("arxiv_id", "title", "authors", "abstract",
                "published", "primary_category", "pdf_url")


def _connect():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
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


SUMMARIES_SCHEMA = """
CREATE TABLE IF NOT EXISTS summaries(
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    content TEXT NOT NULL,                    -- the summary as JSON
    model TEXT NOT NULL,                      -- Gemini model that wrote it
    source_hash TEXT NOT NULL,                -- hash of the paper text + prompt version it came from
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""


def create_database(quiet=False):
    """Create the tables if needed. Safe to call any number of times."""

    config.ensure_dirs()
    Path(DB_NAME).parent.mkdir(parents=True, exist_ok=True)

    with closing(_connect()) as conn, conn:
        _move_legacy_table(conn)
        conn.execute(SCHEMA)
        conn.execute(CHUNKS_SCHEMA)
        conn.execute(EMBEDDINGS_SCHEMA)
        conn.execute(SUMMARIES_SCHEMA)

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


def get_paper_by_id(paper_id):
    """Return the saved paper with this database id as a dict, or None."""
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_papers():
    """Return every saved paper as a dict (with chunk_count), oldest first."""
    with closing(_connect()) as conn:
        rows = conn.execute(
            """
            SELECT papers.*,
                   (SELECT COUNT(*) FROM chunks WHERE chunks.paper_id = papers.id) AS chunk_count
            FROM papers ORDER BY id
            """
        ).fetchall()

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


def replace_chunks(paper_id, chunks):
    """Store a paper's chunks, replacing any it already had.

    `chunks` are chunker.Chunk objects (or dicts with index, text,
    page_start, page_end). All-or-nothing: on error the old chunks stay.
    """
    rows = []
    for chunk in chunks:
        data = chunk if isinstance(chunk, dict) else vars(chunk)
        text = data["text"]
        if not text.strip():
            raise ValueError("chunk text must not be empty")
        if data["page_start"] > data["page_end"]:
            raise ValueError("page_start must not be after page_end")
        rows.append((paper_id, data["index"], data["page_start"], data["page_end"],
                     text, len(text.split())))

    with closing(_connect()) as conn, conn:
        if conn.execute("SELECT 1 FROM papers WHERE id = ?", (paper_id,)).fetchone() is None:
            raise KeyError(f"no saved paper with id {paper_id}")
        conn.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))
        conn.executemany(
            """
            INSERT INTO chunks (paper_id, chunk_index, page_start, page_end, text, word_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def get_chunks(paper_id):
    """Return a paper's chunks as dicts, in order."""
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM chunks WHERE paper_id = ? ORDER BY chunk_index", (paper_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def count_chunks(paper_id):
    with closing(_connect()) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE paper_id = ?", (paper_id,)
        ).fetchone()[0]


def chunks_missing_embeddings(model, paper_id=None):
    """Chunks (id, paper_id, text) that have no embedding for `model` yet."""
    sql = """
        SELECT chunks.id, chunks.paper_id, chunks.text FROM chunks
        LEFT JOIN embeddings ON embeddings.chunk_id = chunks.id AND embeddings.model = ?
        WHERE embeddings.chunk_id IS NULL
    """
    params = [model]
    if paper_id is not None:
        sql += " AND chunks.paper_id = ?"
        params.append(paper_id)
    sql += " ORDER BY chunks.id"

    with closing(_connect()) as conn:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def save_embeddings(model, chunk_ids, vectors):
    """Store one vector per chunk id (replacing any existing ones)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if len(chunk_ids) != len(vectors):
        raise ValueError("need exactly one vector per chunk id")

    with closing(_connect()) as conn, conn:
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings (chunk_id, model, vector) VALUES (?, ?, ?)",
            [(int(chunk_id), model, vector.tobytes())
             for chunk_id, vector in zip(chunk_ids, vectors)],
        )


def load_embeddings(model):
    """Return (chunk_ids int64 array, vectors float32 matrix), ordered by chunk id."""
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT chunk_id, vector FROM embeddings WHERE model = ? ORDER BY chunk_id",
            (model,),
        ).fetchall()

    ids = np.array([row["chunk_id"] for row in rows], dtype=np.int64)
    if not rows:
        return ids, np.zeros((0, 0), dtype=np.float32)
    vectors = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
    return ids, vectors


def embeddings_fingerprint(model):
    """A short hash of which chunks have embeddings for `model`.

    Chunk ids are never reused, so this changes whenever chunks are
    added, removed or re-embedded under new ids.
    """
    with closing(_connect()) as conn:
        ids = [row[0] for row in conn.execute(
            "SELECT chunk_id FROM embeddings WHERE model = ? ORDER BY chunk_id", (model,)
        )]
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()


def all_chunks():
    """Every chunk as (id, paper_id, text) dicts, ordered by id."""
    with closing(_connect()) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT id, paper_id, text FROM chunks ORDER BY id"
        ).fetchall()]


def chunks_fingerprint():
    """A short hash of which chunks exist (chunk ids are never reused)."""
    with closing(_connect()) as conn:
        ids = [row[0] for row in conn.execute("SELECT id FROM chunks ORDER BY id")]
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()


def get_chunks_by_ids(chunk_ids):
    """Chunks with their paper's arxiv_id and title, as {chunk_id: dict}."""
    chunk_ids = [int(i) for i in chunk_ids]
    if not chunk_ids:
        return {}
    placeholders = ", ".join("?" for _ in chunk_ids)
    with closing(_connect()) as conn:
        rows = conn.execute(
            f"""
            SELECT chunks.*, papers.arxiv_id, papers.title
            FROM chunks JOIN papers ON papers.id = chunks.paper_id
            WHERE chunks.id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()
    return {row["id"]: dict(row) for row in rows}


def chunk_ids_for_papers(paper_ids):
    """All chunk ids belonging to the given paper ids."""
    paper_ids = [int(i) for i in paper_ids]
    if not paper_ids:
        return []
    placeholders = ", ".join("?" for _ in paper_ids)
    with closing(_connect()) as conn:
        return [row[0] for row in conn.execute(
            f"SELECT id FROM chunks WHERE paper_id IN ({placeholders}) ORDER BY id",
            paper_ids,
        )]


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


# ---------- summaries ----------

def save_summary(paper_id, content, model, source_hash):
    """Store (or replace) a paper's summary. content is a JSON string."""
    json.loads(content)                       # refuse anything that isn't JSON
    with closing(_connect()) as conn, conn:
        conn.execute(
            """INSERT INTO summaries(paper_id, content, model, source_hash)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(paper_id) DO UPDATE SET content = excluded.content,
                   model = excluded.model, source_hash = excluded.source_hash,
                   created_at = datetime('now')""",
            (int(paper_id), content, model, source_hash),
        )


def delete_paper(arxiv_id):
    """Delete a paper and, through ON DELETE CASCADE, its chunks, embeddings and summary.

    Returns True if a paper was deleted, False if there was none with that ID.
    """
    with closing(_connect()) as conn, conn:
        cursor = conn.execute("DELETE FROM papers WHERE arxiv_id = ?", (arxiv_id,))
    return cursor.rowcount > 0


def get_summary(paper_id):
    """The stored summary row as a dict (content still JSON text), or None."""
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM summaries WHERE paper_id = ?", (int(paper_id),)).fetchone()
    return dict(row) if row else None
