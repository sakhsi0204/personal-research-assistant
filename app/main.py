"""Command-line interface.

Run from the project root:
    python -m app.main search "retrieval augmented generation"
    python -m app.main search "retrieval augmented generation" --all   # plain list
    python -m app.main add 1706.03762
    python -m app.main list
    python -m app.main chunk              # (re)chunk every paper with a PDF
    python -m app.main chunks 1706.03762  # inspect a paper's chunks
    python -m app.main find "why scale dot products"   # search your library by meaning
"""

import argparse
import shutil
import sys
import textwrap
import urllib.error

import arxiv
import requests

from app import arxiv_client, database, library, retriever
from app.embeddings import get_embedder

NETWORK_ERRORS = (urllib.error.URLError, arxiv.ArxivError, requests.exceptions.RequestException)


def _short_authors(authors, limit=3):
    if len(authors) <= limit:
        return ", ".join(authors)
    return ", ".join(authors[:limit]) + f" + {len(authors) - limit} more"


def _is_interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def _text_width():
    return min(shutil.get_terminal_size((90, 24)).columns, 100) - 2


def _print_search_list(papers):
    for number, paper in enumerate(papers, start=1):
        print(f"{number}. [{paper.arxiv_id}] {paper.title}")
        print(f"   {_short_authors(paper.authors)} · {paper.published} · {paper.primary_category}")
        abstract = textwrap.shorten(paper.abstract, width=200, placeholder="…")
        print(textwrap.indent(textwrap.fill(abstract, width=90), "   "))
        print()

    print("Add a paper with:  python -m app.main add <arxiv_id>")


def _show_paper(paper, position, total, query):
    width = _text_width()
    tags = []
    if arxiv_client.is_exact_title(paper, query):
        tags.append("★ exact title match")
    if database.get_paper(paper.arxiv_id):
        tags.append("✓ in your library")

    print("─" * width)
    print(f"Result {position} of {total}" + "".join(f"  ·  {tag}" for tag in tags))
    print()
    print(textwrap.fill(f"[{paper.arxiv_id}] {paper.title}", width=width))
    print(textwrap.fill(_short_authors(paper.authors, limit=6), width=width))
    print(f"{paper.published} · {paper.primary_category} · https://arxiv.org/abs/{paper.arxiv_id}")
    print()
    print(textwrap.fill(paper.abstract, width=width))
    print("─" * width)


BROWSE_PROMPT = "[n]ext  [p]revious  [a]dd to library  [q]uit > "


def browse(papers, query, read=None):
    """Show one paper at a time; n/p move, a adds, q quits. Enter = next."""
    read = read or input
    database.create_database(quiet=True)
    index = 0
    show = True

    while True:
        if show:
            _show_paper(papers[index], index + 1, len(papers), query)
        show = False

        try:
            choice = read(BROWSE_PROMPT).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if choice in ("n", "next", ""):
            if index + 1 < len(papers):
                index += 1
                show = True
            else:
                print("That was the last result.")
        elif choice in ("p", "prev", "previous"):
            if index > 0:
                index -= 1
                show = True
            else:
                print("This is the first result.")
        elif choice in ("a", "add"):
            _add_one(papers[index].arxiv_id, download=True)
        elif choice in ("q", "quit", "exit"):
            return
        else:
            print("Type n, p, a or q.")


def cmd_search(args):
    outcome = arxiv_client.search_arxiv(args.query, max_results=args.max_results)
    papers = outcome.papers

    if not papers:
        print("No results.")
        return 0

    if outcome.used_fallback:
        print("No paper matched all your words; showing the closest matches.\n")

    if args.all or not _is_interactive():
        _print_search_list(papers)
    else:
        browse(papers, args.query)

    return 0


def _add_one(raw_id, download):
    """Add one paper and report the result. Returns True on success."""
    try:
        row = library.add_from_arxiv(raw_id, download=download)
    except (ValueError, LookupError) as error:
        print(f"✗ {raw_id}: {error}", file=sys.stderr)
        return False
    except (*NETWORK_ERRORS, OSError) as error:
        print(f"✗ {raw_id}: network or file error: {error}", file=sys.stderr)
        return False

    if row["pdf_path"]:
        note = f"{row['pdf_path']}, {row['chunk_count']} chunks"
    else:
        note = "PDF not downloaded"
    print(f"✓ [{row['arxiv_id']}] {row['title']}  ({note})")
    return True


def cmd_add(args):
    failures = 0

    for raw_id in args.arxiv_ids:
        if not _add_one(raw_id, download=not args.no_download):
            failures += 1

    return 1 if failures else 0


def cmd_list(args):
    database.create_database(quiet=True)
    papers = database.list_papers()

    if not papers:
        print("Library is empty. Add a paper with:  python -m app.main add <arxiv_id>")
        return 0

    for paper in papers:
        label = paper["arxiv_id"] or f"id {paper['id']}"
        pdf = f"PDF ✓ · {paper['chunk_count']} chunks" if paper["pdf_path"] else "no PDF"
        print(f"[{label}] {paper['title']}")
        print(f"   {_short_authors(paper['authors'])} · {paper['published'] or '—'} · {pdf}")

    print(f"\n{len(papers)} paper(s)")
    return 0


def cmd_chunk(args):
    """Re-chunk the given papers, or every paper with a PDF."""
    database.create_database(quiet=True)

    if args.arxiv_ids:
        ids = args.arxiv_ids
    else:
        ids = [p["arxiv_id"] for p in database.list_papers() if p["arxiv_id"] and p["pdf_path"]]
        if not ids:
            print("No papers with PDFs to chunk.")
            return 0

    failures = 0
    for raw_id in ids:
        try:
            arxiv_id = arxiv_client.normalize_arxiv_id(raw_id)
            count = library.chunk_paper(arxiv_id)
        except (ValueError, KeyError, OSError) as error:
            message = error.args[0] if isinstance(error, KeyError) else error
            print(f"✗ {raw_id}: {message}", file=sys.stderr)
            failures += 1
            continue
        print(f"✓ [{arxiv_id}] {count} chunks (embedded)")

    return 1 if failures else 0


def cmd_chunks(args):
    """Show a paper's chunks with their pages."""
    database.create_database(quiet=True)
    paper = database.get_paper(arxiv_client.normalize_arxiv_id(args.arxiv_id))
    if paper is None:
        print(f"Error: {args.arxiv_id} is not in your library", file=sys.stderr)
        return 1

    chunks = database.get_chunks(paper["id"])
    if not chunks:
        print(f"[{paper['arxiv_id']}] has no chunks yet. Run:  python -m app.main chunk {paper['arxiv_id']}")
        return 0

    width = _text_width()
    print(f"[{paper['arxiv_id']}] {paper['title']}: {len(chunks)} chunks\n")
    for chunk in chunks[: args.limit]:
        pages = _pages(chunk)
        print(f"#{chunk['chunk_index']}  {pages}  ·  {chunk['word_count']} words")
        print(textwrap.fill(chunk["text"], width=width))
        print()

    if len(chunks) > args.limit:
        print(f"… {len(chunks) - args.limit} more (use --limit to show more)")
    return 0


def _pages(item):
    if item["page_start"] == item["page_end"]:
        return f"p.{item['page_start']}"
    return f"pp.{item['page_start']}-{item['page_end']}"


def _found_by(result):
    """e.g. "keywords #1 · meaning #4" (where each method ranked this chunk)."""
    parts = []
    if result["bm25_rank"]:
        parts.append(f"keywords #{result['bm25_rank']}")
    if result["dense_rank"]:
        parts.append(f"meaning #{result['dense_rank']}")
    return " · ".join(parts)


def cmd_find(args):
    """Search your library's chunks (hybrid keyword + meaning search, reranked)."""
    database.create_database(quiet=True)

    try:
        arxiv_ids = [arxiv_client.normalize_arxiv_id(i) for i in args.papers] if args.papers else None
        missing = database.chunks_missing_embeddings(get_embedder().model_name)
        results = retriever.search(args.query, top_k=args.top_k, arxiv_ids=arxiv_ids,
                                   mode=args.mode, rerank=not args.no_rerank)
    except KeyError as error:
        print(f"Error: {error.args[0]}", file=sys.stderr)
        return 1

    if missing and args.mode != "bm25":
        print(f"Note: {len(missing)} chunks are not embedded yet, so meaning search can't find them. "
              "Run:  python -m app.main chunk", file=sys.stderr)

    if not results:
        print("No matching chunks. Add papers with:  python -m app.main add <arxiv_id>")
        return 0

    width = _text_width()
    for rank, result in enumerate(results, start=1):
        label = "reranker score" if result["reranked"] else "score"
        details = [_pages(result), f"{label} {result['score']:.2f}"]
        if _found_by(result):
            details.append(f"found by {_found_by(result)}")
        print(f"{rank}. [{result['arxiv_id']}] {result['title']}")
        print("   " + "  ·  ".join(details))
        text = result["text"] if args.full else textwrap.shorten(result["text"], 300, placeholder="…")
        print(textwrap.indent(textwrap.fill(text, width=width - 3), "   "))
        print()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m app.main",
                                     description="Personal Research Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    search = sub.add_parser("search", help="search arXiv")
    search.add_argument("query")
    search.add_argument("-n", "--max-results", type=int, default=10)
    search.add_argument("--all", action="store_true",
                        help="print all results as a list instead of browsing one at a time")
    search.set_defaults(func=cmd_search)

    add = sub.add_parser("add", help="add papers to the library by arXiv ID or URL")
    add.add_argument("arxiv_ids", nargs="+", metavar="arxiv_id")
    add.add_argument("--no-download", action="store_true",
                     help="save metadata only, skip the PDF")
    add.set_defaults(func=cmd_add)

    lst = sub.add_parser("list", help="list papers in the library")
    lst.set_defaults(func=cmd_list)

    chunk = sub.add_parser("chunk", help="(re)build chunks and embeddings (default: all papers with PDFs)")
    chunk.add_argument("arxiv_ids", nargs="*", metavar="arxiv_id")
    chunk.set_defaults(func=cmd_chunk)

    find = sub.add_parser("find", help="search your library (keywords + meaning, reranked)")
    find.add_argument("query")
    find.add_argument("-k", "--top-k", type=int, default=None,
                      help="how many chunks to return (default: TOP_K from .env, 5)")
    find.add_argument("--papers", nargs="+", metavar="arxiv_id",
                      help="only search these papers")
    find.add_argument("--full", action="store_true", help="show whole chunks")
    find.add_argument("--mode", choices=retriever.MODES, default="hybrid",
                      help="hybrid (default): keywords + meaning; dense: meaning only; bm25: keywords only")
    find.add_argument("--no-rerank", action="store_true", help="skip the reranker")
    find.set_defaults(func=cmd_find)

    chunks = sub.add_parser("chunks", help="show a paper's chunks and their pages")
    chunks.add_argument("arxiv_id")
    chunks.add_argument("--limit", type=int, default=3, help="how many chunks to show (default 3)")
    chunks.set_defaults(func=cmd_chunks)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except NETWORK_ERRORS as error:
        print(f"Network error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
