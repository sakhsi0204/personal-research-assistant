"""Command-line interface.

Run from the project root:
    python -m app.main search "retrieval augmented generation"
    python -m app.main search "retrieval augmented generation" --all   # plain list
    python -m app.main add 1706.03762
    python -m app.main list
    python -m app.main chunk              # (re)chunk every paper with a PDF
    python -m app.main chunks 1706.03762  # inspect a paper's chunks
    python -m app.main find "why scale dot products"   # search your library
    python -m app.main models --check     # check the Gemini key and model work
    python -m app.main ask "what dropout rate was used?"   # answer with citations
"""

import argparse
import shutil
import sys
import textwrap
import urllib.error

import arxiv
import requests

import json

from app import arxiv_client, config, database, library, rag, retriever, summarizer
from app.llm import LLMError, get_llm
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


def _library_paper(raw_id):
    """(arxiv_id, row) for a paper in the library; raises KeyError/ValueError with a clear message."""
    arxiv_id = arxiv_client.normalize_arxiv_id(raw_id)
    row = database.get_paper(arxiv_id)
    if row is None:
        raise KeyError(f"{arxiv_id} is not in your library")
    return arxiv_id, row


def cmd_show(args):
    """Everything the library knows about one paper."""
    database.create_database(quiet=True)
    try:
        arxiv_id, row = _library_paper(args.arxiv_id)
    except KeyError as error:
        print(f"Error: {error.args[0]}", file=sys.stderr)
        return 1
    width = _text_width()

    chunks = database.get_chunks(row["id"])
    print(textwrap.fill(row["title"], width))
    print(f"arXiv {arxiv_id} · {row['primary_category'] or '—'} · published {row['published'] or '—'}"
          f" · added {(row['added_at'] or '')[:10] or '—'}")
    print(f"https://arxiv.org/abs/{arxiv_id}")
    print(textwrap.fill("Authors: " + (", ".join(row["authors"]) or "—"), width, subsequent_indent="  "))
    print()

    if not row["pdf_path"]:
        print(f"PDF:      not downloaded (python -m app.main add {arxiv_id} downloads it)")
    elif not library.resolve_pdf_path(row["pdf_path"]).is_file():
        print(f"PDF:      missing from {row['pdf_path']} (python -m app.main add {arxiv_id} downloads it again)")
    else:
        print(f"PDF:      {row['pdf_path']}")

    if chunks:
        missing = len(database.chunks_missing_embeddings(get_embedder().model_name, row["id"]))
        embedded = "all embedded" if not missing else f"{missing} not embedded yet (run: chunk {arxiv_id})"
        print(f"Chunks:   {len(chunks)} covering pp.{chunks[0]['page_start']}-"
              f"{max(c['page_end'] for c in chunks)}, {embedded}")
    else:
        print("Chunks:   none (the paper can't be searched until it has a PDF and chunks)")

    summary = database.get_summary(row["id"])
    if summary:
        print(f"Summary:  saved {summary['created_at'][:10]} by {summary['model']} "
              f"(python -m app.main summarize {arxiv_id})")
    else:
        print(f"Summary:  none yet (python -m app.main summarize {arxiv_id})")

    print()
    print(textwrap.fill(" ".join((row["abstract"] or "No abstract saved.").split()), width))
    return 0


def cmd_remove(args, read=None):
    """Remove papers with their chunks, embeddings, summary and (by default) PDF."""
    database.create_database(quiet=True)
    found, failures = [], 0
    for raw_id in dict.fromkeys(args.arxiv_ids):
        try:
            found.append(_library_paper(raw_id))
        except (KeyError, ValueError) as error:
            print(f"✗ {raw_id}: {error.args[0]}", file=sys.stderr)
            failures += 1
    if not found:
        return 1

    print(f"This removes {len(found)} paper(s) with their chunks, embeddings and summaries"
          + ("" if args.keep_pdf else ", and their downloaded PDFs") + ":")
    for arxiv_id, row in found:
        print(f"  [{arxiv_id}] {row['title']}")

    if not args.yes:
        if read is None and not _is_interactive():
            print("Error: not removing without confirmation; add --yes to confirm.", file=sys.stderr)
            return 1
        try:
            answer = (read or input)("Remove? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer not in ("y", "yes"):
            print("Nothing removed.")
            return 1

    for arxiv_id, _ in found:
        removed = library.remove_paper(arxiv_id, delete_pdf=not args.keep_pdf)
        extra = f"{removed['chunks']} chunks" + (", summary" if removed["summary"] else "")
        if removed["pdf_deleted"]:
            extra += ", PDF"
        print(f"✓ removed [{arxiv_id}] ({extra})")
        if removed["pdf_kept"]:
            print(f"  PDF kept: {removed['pdf_kept']}")
    return 1 if failures else 0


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


def _fill_lines(text, width):
    """Wrap text to width but keep its line breaks, so lists stay lists."""
    lines = []
    for line in text.splitlines():
        if not line.strip():
            lines.append("")
            continue
        bullet = line[:len(line) - len(line.lstrip())] + ("  " if line.lstrip().startswith(("- ", "* ")) else "")
        lines.append(textwrap.fill(line.strip(), width=width,
                                   initial_indent=line[:len(line) - len(line.lstrip())],
                                   subsequent_indent=bullet))
    return "\n".join(lines)


def cmd_ask(args):
    """Answer a question from your papers, with checked citations."""
    database.create_database(quiet=True)
    try:
        arxiv_ids = [arxiv_client.normalize_arxiv_id(i) for i in args.papers] if args.papers else None
        answer = rag.ask(args.question, arxiv_ids=arxiv_ids, top_k=args.top_k,
                         mode=args.mode, rerank=not args.no_rerank,
                         rewrite=args.rewrite)
    except KeyError as error:
        print(f"Error: {error.args[0]}", file=sys.stderr)
        return 1
    except LLMError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    width = _text_width()
    print(_fill_lines(answer.text, width))

    if answer.cited_sources:
        print("\nSources:")
        for source in answer.cited_sources:
            print(f"  [{source.number}] {source.title}, {source.pages}  (arXiv {source.arxiv_id})")

    if answer.uncovered_papers:
        print(f"\nNote: no cited passage from {', '.join(answer.uncovered_papers)}; "
              f"its passages may not address the question (see --show-sources).", file=sys.stderr)
    if answer.invalid_citations:
        numbers = ", ".join(f"[{n}]" for n in answer.invalid_citations)
        print(f"\nWarning: the answer cites {numbers}, which "
              f"{'is' if len(answer.invalid_citations) == 1 else 'are'} not among the "
              f"{len(answer.sources)} passages it was given. Treat those claims with care.",
              file=sys.stderr)
    if answer.uncited:
        print("\nWarning: the answer cites no passages, so it can't be checked.", file=sys.stderr)
    if answer.truncated:
        print("\nNote: the answer was cut off because it hit the length limit.", file=sys.stderr)
    if not answer.sources:
        print("\nNo passages matched. Add papers with:  python -m app.main add <arxiv_id>")
    elif answer.not_found:
        print("\nTip: the search may have missed the right passage, often because the question's "
              "wording differs from the paper's.")
        if not args.rewrite:
            print("  - Try again with --rewrite: Gemini rewrites the question into search queries "
                  "using the papers' abstracts.")
        print("  - Or rephrase it in the paper's own terms, or use more passages with -k 10. "
              "--show-sources shows what was searched.")

    if args.show_sources and answer.sources:
        print("\nAll passages given to Gemini:")
        for source in answer.sources:
            used = "cited" if source.number in answer.cited else "not cited"
            print(f"\n  [{source.number}] {source.title}, {source.pages}  ({used})")
            print(textwrap.indent(textwrap.fill(
                textwrap.shorten(source.text, 400, placeholder="…"), width=width - 4), "    "))

    if answer.rewrite_error:
        print(f"\nNote: couldn't rewrite the question for search, so it was searched as typed "
              f"({answer.rewrite_error.splitlines()[0]})", file=sys.stderr)
    if args.verbose and answer.search_queries:
        print("\nAlso searched for:")
        for query in answer.search_queries:
            print(f"  - {query}")
    if args.verbose and answer.model:
        print(f"\n({answer.model} · {answer.input_tokens} tokens in, {answer.output_tokens} out · "
              f"search {answer.retrieval_seconds:.1f}s, answer {answer.generation_seconds:.1f}s)")
    return 0


def _pages_label(pages):
    if not pages:
        return "(no page)"
    return f"(p.{pages[0]})" if len(pages) == 1 else f"(pp.{', '.join(map(str, pages))})"


def _print_summary(summary, width):
    print(f"{summary.title}  (arXiv {summary.arxiv_id})")
    for name in summarizer.SECTIONS:
        print(f"\n{summarizer.SECTION_TITLES[name]}")
        points = summary.sections.get(name, [])
        if not points:
            print("  - The paper doesn't state any." if name == "limitations" else "  - (none)")
        for point in points:
            print(textwrap.fill(f"{point['text']} {_pages_label(point['pages'])}", width=width,
                                initial_indent="  - ", subsequent_indent="    "))


def cmd_summarize(args):
    """Structured summary of each paper: problem, method, key results, limitations."""
    database.create_database(quiet=True)
    width, failures = _text_width(), 0
    for i, raw_id in enumerate(args.arxiv_ids):
        if i:
            print("\n" + "─" * min(width, 60) + "\n")
        try:
            summary = summarizer.summarize(arxiv_client.normalize_arxiv_id(raw_id), refresh=args.refresh)
        except (KeyError, FileNotFoundError) as error:
            print(f"Error: {error.args[0] if isinstance(error, KeyError) else error}", file=sys.stderr)
            failures += 1
            continue
        except (LLMError, ValueError) as error:
            print(f"Error [{raw_id}]: {error}", file=sys.stderr)
            failures += 1
            continue

        if args.json:
            print(json.dumps({"arxiv_id": summary.arxiv_id, "title": summary.title,
                              "model": summary.model, **summary.sections}, indent=2))
        else:
            _print_summary(summary, width)

        if summary.invalid_pages:
            print(f"\nWarning: removed citations to pages not in the paper: {summary.invalid_pages}",
                  file=sys.stderr)
        if summary.uncited_points:
            print(f"\nWarning: {summary.uncited_points} point(s) have no page to check them against.",
                  file=sys.stderr)
        if summary.omitted_pages:
            print(f"\nNote: the paper was too long to send whole; pages "
                  f"{summary.omitted_pages[0]}-{summary.omitted_pages[-1]} were left out.", file=sys.stderr)
        if not args.json:
            if summary.cached:
                print(f"\n(saved summary from {summary.created_at}, {summary.model} · "
                      f"--refresh to write a new one)")
            elif args.verbose:
                print(f"\n({summary.model} · {summary.input_tokens} tokens in, "
                      f"{summary.output_tokens} out · {summary.seconds:.1f}s)")
    return 1 if failures else 0


def cmd_models(args):
    """List the Gemini models the API key can use, or test the configured one."""
    llm = get_llm()
    try:
        if args.check:
            result = llm.generate("Reply with exactly: OK", max_output_tokens=20)
            print(f"✓ {result.model} answered in {result.seconds:.1f}s: {result.text!r}")
            return 0
        names = llm.list_models()
    except LLMError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    for name in names:
        marker = "  ← GEMINI_MODEL" if name == config.GEMINI_MODEL else ""
        print(f"{name}{marker}")
    if config.GEMINI_MODEL not in names:
        print(f"\nWarning: GEMINI_MODEL={config.GEMINI_MODEL!r} is not in this list.", file=sys.stderr)
        return 1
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

    show = sub.add_parser("show", help="details of one paper: authors, abstract, PDF, chunks, summary")
    show.add_argument("arxiv_id")
    show.set_defaults(func=cmd_show)

    remove = sub.add_parser("remove", help="remove papers (with their chunks, embeddings, summary and PDF)")
    remove.add_argument("arxiv_ids", nargs="+", metavar="arxiv_id")
    remove.add_argument("--keep-pdf", action="store_true", help="keep the downloaded PDF files")
    remove.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    remove.set_defaults(func=cmd_remove)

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

    ask = sub.add_parser("ask", help="answer a question from your papers, with citations")
    ask.add_argument("question")
    ask.add_argument("--papers", nargs="+", metavar="arxiv_id",
                     help="only use these papers; with two or more, each is searched on its own "
                          "and the answer covers them one by one")
    ask.add_argument("-k", "--top-k", type=int, default=None,
                     help="how many passages to give Gemini (default: TOP_K, 5); with several "
                          "--papers, passages per paper (default: PASSAGES_PER_PAPER, 4)")
    ask.add_argument("--mode", choices=retriever.MODES, default="hybrid",
                     help="how passages are found (default: hybrid)")
    ask.add_argument("--no-rerank", action="store_true", help="skip the reranker")
    ask.add_argument("--rewrite", action="store_true",
                     help="let Gemini rewrite the question into search queries using the papers' "
                          "abstracts first (try it when no answer is found)")
    ask.add_argument("--show-sources", action="store_true",
                     help="also print every passage Gemini was given")
    ask.add_argument("-v", "--verbose", action="store_true", help="show model, tokens and timing")
    ask.set_defaults(func=cmd_ask)

    summarize = sub.add_parser("summarize", help="structured summary of a paper "
                                                 "(problem, method, key results, limitations)")
    summarize.add_argument("arxiv_ids", nargs="+", metavar="arxiv_id")
    summarize.add_argument("--refresh", action="store_true",
                           help="write a new summary instead of using the saved one")
    summarize.add_argument("--json", action="store_true", help="print the summary as JSON")
    summarize.add_argument("-v", "--verbose", action="store_true", help="show model, tokens and timing")
    summarize.set_defaults(func=cmd_summarize)

    models = sub.add_parser("models", help="list Gemini models your API key can use")
    models.add_argument("--check", action="store_true",
                        help="send one tiny test prompt to the configured model")
    models.set_defaults(func=cmd_models)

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
