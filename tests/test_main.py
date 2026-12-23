import pytest

from app import arxiv_client, library
from app.arxiv_client import Paper, SearchOutcome
from app.main import main
from tests.conftest import FakeClient, make_result

PAPER = Paper(
    arxiv_id="1706.03762",
    title="Attention Is All You Need",
    authors=["A", "B", "C", "D", "E"],
    abstract="The dominant sequence transduction models.",
    published="2017-06-12",
    pdf_url="https://arxiv.org/pdf/1706.03762v7",
    primary_category="cs.CL",
)


@pytest.fixture
def fake_arxiv(monkeypatch, sample_pdf):
    """Route the CLI's arXiv calls to a fake client."""
    client = FakeClient(
        results_by_id={"1706.03762": make_result(pdf_href=sample_pdf.as_uri())},
        search_results=[make_result(pdf_href=sample_pdf.as_uri())],
    )
    monkeypatch.setattr(arxiv_client, "_client", client)
    return client


def test_search_prints_results(tmp_data_dir, fake_arxiv, capsys):
    assert main(["search", "attention"]) == 0
    out = capsys.readouterr().out
    assert "1. [1706.03762] Attention Is All You Need" in out
    assert "Ashish Vaswani, Noam Shazeer" in out


def test_search_shortens_long_author_lists(monkeypatch, capsys):
    monkeypatch.setattr(arxiv_client, "search_arxiv",
                        lambda q, max_results: SearchOutcome([PAPER]))
    main(["search", "x"])
    assert "A, B, C + 2 more" in capsys.readouterr().out


def test_search_with_no_results(monkeypatch, capsys):
    monkeypatch.setattr(arxiv_client, "search_arxiv",
                        lambda q, max_results: SearchOutcome([]))
    assert main(["search", "x"]) == 0
    assert "No results." in capsys.readouterr().out


def test_search_bad_max_results_is_an_error(fake_arxiv, capsys):
    assert main(["search", "x", "-n", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_list_empty_library(tmp_data_dir, capsys):
    assert main(["list"]) == 0
    assert "Library is empty" in capsys.readouterr().out


def test_add_then_list(tmp_data_dir, fake_arxiv, capsys):
    assert main(["add", "1706.03762"]) == 0
    assert "✓ [1706.03762] Attention Is All You Need" in capsys.readouterr().out

    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "[1706.03762] Attention Is All You Need" in out
    assert "PDF ✓" in out
    assert "1 paper(s)" in out


def test_add_no_download(tmp_data_dir, fake_arxiv, capsys):
    assert main(["add", "--no-download", "1706.03762"]) == 0
    assert "PDF not downloaded" in capsys.readouterr().out


def test_add_reports_bad_ids_but_continues(tmp_data_dir, fake_arxiv, capsys):
    assert main(["add", "not-an-id", "1706.03762", "9999.99999"]) == 1
    captured = capsys.readouterr()
    assert "✗ not-an-id" in captured.err
    assert "✗ 9999.99999" in captured.err
    assert "✓ [1706.03762]" in captured.out


def test_add_reports_network_errors(tmp_data_dir, monkeypatch, capsys):
    import requests

    def offline(*args, **kwargs):
        raise requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(library, "add_from_arxiv", offline)
    assert main(["add", "1706.03762"]) == 1
    assert "network or file error" in capsys.readouterr().err


def test_unknown_command_exits():
    with pytest.raises(SystemExit):
        main(["fly"])


# ---------- browsing results one at a time ----------

from app import database, main as cli
from app.main import browse

THREE = [
    Paper("1111.11111", "First paper", ["A"], "Abstract one.", "2020-01-01", "u1", "cs.LG"),
    Paper("2222.22222", "Second paper", ["B"], "Abstract two.", "2021-01-01", "u2", "cs.CL"),
    Paper("3333.33333", "Third paper", ["C"], "Abstract three.", "2022-01-01", "u3", "cs.CV"),
]


def keys(*presses):
    """A fake input() that returns the given key presses, then quits."""
    queue = list(presses)
    return lambda prompt: queue.pop(0) if queue else "q"


def shown_titles(out):
    return [line for line in out.splitlines() if line.startswith("[")]


def test_browse_shows_best_match_first(tmp_data_dir, capsys):
    browse(THREE, "first paper", read=keys("q"))
    out = capsys.readouterr().out
    assert "Result 1 of 3" in out
    assert shown_titles(out) == ["[1111.11111] First paper"]
    assert "Abstract one." in out
    assert "https://arxiv.org/abs/1111.11111" in out


def test_browse_next_and_previous(tmp_data_dir, capsys):
    browse(THREE, "x", read=keys("n", "n", "p"))
    assert shown_titles(capsys.readouterr().out) == [
        "[1111.11111] First paper",
        "[2222.22222] Second paper",
        "[3333.33333] Third paper",
        "[2222.22222] Second paper",
    ]


def test_browse_enter_means_next(tmp_data_dir, capsys):
    browse(THREE, "x", read=keys(""))
    assert "Result 2 of 3" in capsys.readouterr().out


def test_browse_stops_at_both_ends(tmp_data_dir, capsys):
    browse(THREE, "x", read=keys("p", "n", "n", "n"))
    out = capsys.readouterr().out
    assert "This is the first result." in out
    assert "That was the last result." in out
    assert len(shown_titles(out)) == 3  # nothing redrawn at the ends


def test_browse_unknown_key_shows_help(tmp_data_dir, capsys):
    browse(THREE, "x", read=keys("z"))
    assert "Type n, p, a or q." in capsys.readouterr().out


def test_browse_marks_exact_title_and_library_papers(tmp_data_dir, capsys):
    database.create_database(quiet=True)
    database.add_paper(THREE[0])
    browse(THREE, "First paper", read=keys("n"))
    out = capsys.readouterr().out
    first, second = out.split("Result 2 of 3")
    assert "★ exact title match" in first and "✓ in your library" in first
    assert "★" not in second and "✓ in your library" not in second


def test_browse_add_adds_the_current_paper(tmp_data_dir, monkeypatch, capsys):
    added = []
    monkeypatch.setattr(cli, "_add_one", lambda arxiv_id, download: added.append(arxiv_id))
    browse(THREE, "x", read=keys("n", "a"))
    assert added == ["2222.22222"]


def test_browse_add_really_saves_the_paper(tmp_data_dir, fake_arxiv, capsys):
    paper = arxiv_client.search_papers("attention")[0]
    browse([paper], "x", read=keys("a"))
    assert database.get_paper("1706.03762")["pdf_path"]
    assert "✓ [1706.03762]" in capsys.readouterr().out


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_browse_ctrl_d_or_ctrl_c_quits(tmp_data_dir, error):
    def read(prompt):
        raise error
    browse(THREE, "x", read=read)  # returns without raising


def test_search_browses_in_a_terminal(tmp_data_dir, fake_arxiv, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", keys("q"))
    assert main(["search", "attention"]) == 0
    out = capsys.readouterr().out
    assert "Result 1 of 1" in out
    assert "1. [1706.03762]" not in out


def test_search_all_flag_prints_list_even_in_a_terminal(tmp_data_dir, fake_arxiv, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    assert main(["search", "attention", "--all"]) == 0
    assert "1. [1706.03762]" in capsys.readouterr().out


def test_search_says_when_results_are_loose_matches(monkeypatch, capsys):
    monkeypatch.setattr(arxiv_client, "search_arxiv",
                        lambda q, max_results: SearchOutcome([PAPER], used_fallback=True))
    main(["search", "x"])
    assert "No paper matched all your words" in capsys.readouterr().out


# ---------- chunk / chunks commands ----------

def test_add_reports_chunk_count(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    assert "chunks)" in capsys.readouterr().out


def test_list_shows_chunk_count(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    capsys.readouterr()
    main(["list"])
    assert "PDF ✓ · 1 chunks" in capsys.readouterr().out


def test_chunk_all_papers(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    capsys.readouterr()
    assert main(["chunk"]) == 0
    assert "✓ [1706.03762] 1 chunks" in capsys.readouterr().out


def test_chunk_with_empty_library(tmp_data_dir, capsys):
    assert main(["chunk"]) == 0
    assert "No papers with PDFs" in capsys.readouterr().out


def test_chunk_reports_problems(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "--no-download", "1706.03762"])
    capsys.readouterr()
    assert main(["chunk", "1706.03762", "2005.11401", "bad-id"]) == 1
    err = capsys.readouterr().err
    assert "✗ 1706.03762: 1706.03762 has no downloaded PDF" in err
    assert "✗ 2005.11401: no saved paper" in err
    assert "✗ bad-id: not a valid arXiv ID" in err


def test_chunks_shows_text_and_pages(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    capsys.readouterr()
    assert main(["chunks", "1706.03762"]) == 0
    out = capsys.readouterr().out
    assert "1 chunks" in out
    assert "#0  pp.1-3" in out
    assert "Transformers use self attention" in out


def test_chunks_limit(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    library.chunk_paper("1706.03762", chunk_size=5, overlap=0)
    capsys.readouterr()
    main(["chunks", "1706.03762", "--limit", "1"])
    out = capsys.readouterr().out
    assert "#0" in out and "#1" not in out
    assert "more (use --limit" in out


def test_chunks_paper_not_in_library(tmp_data_dir, capsys):
    assert main(["chunks", "1706.03762"]) == 1
    assert "not in your library" in capsys.readouterr().err


def test_chunks_paper_without_chunks(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "--no-download", "1706.03762"])
    capsys.readouterr()
    assert main(["chunks", "1706.03762"]) == 0
    assert "has no chunks yet" in capsys.readouterr().out


# ---------- find ----------

def test_find_shows_matching_chunks(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    capsys.readouterr()
    assert main(["find", "self attention sequences"]) == 0
    out = capsys.readouterr().out
    assert "1. [1706.03762] Attention Is All You Need" in out
    assert "pp.1-3" in out and "reranker score" in out
    assert "found by keywords #1 · meaning #1" in out


def test_find_limited_to_papers(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    capsys.readouterr()
    assert main(["find", "attention", "--papers", "https://arxiv.org/abs/1706.03762v7"]) == 0
    assert "[1706.03762]" in capsys.readouterr().out


def test_find_paper_not_in_library(tmp_data_dir, capsys):
    assert main(["find", "attention", "--papers", "1706.03762"]) == 1
    assert "not in your library" in capsys.readouterr().err


def test_find_in_empty_library(tmp_data_dir, capsys):
    assert main(["find", "anything"]) == 0
    assert "No matching chunks" in capsys.readouterr().out


def test_find_warns_about_chunks_without_embeddings(tmp_data_dir, fake_arxiv, capsys):
    from app.chunker import Chunk
    main(["add", "1706.03762"])
    database.replace_chunks(database.get_paper("1706.03762")["id"], [Chunk(0, "Unembedded.", 1, 1)])
    capsys.readouterr()
    main(["find", "anything"])
    assert "1 chunks are not embedded yet" in capsys.readouterr().err


def test_find_full_and_top_k(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    library.chunk_paper("1706.03762", chunk_size=5, overlap=0)
    capsys.readouterr()
    main(["find", "attention", "-k", "2", "--full"])
    out = capsys.readouterr().out
    assert "1. [" in out and "2. [" in out and "3. [" not in out


def test_find_keyword_mode(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    capsys.readouterr()
    assert main(["find", "self attention", "--mode", "bm25"]) == 0
    out = capsys.readouterr().out
    assert "found by keywords #1" in out and "meaning" not in out


def test_find_without_reranker(tmp_data_dir, fake_arxiv, capsys):
    main(["add", "1706.03762"])
    capsys.readouterr()
    main(["find", "self attention", "--no-rerank"])
    out = capsys.readouterr().out
    assert "reranker score" not in out and "score" in out


def test_find_rejects_unknown_mode():
    with pytest.raises(SystemExit):
        main(["find", "x", "--mode", "magic"])


# ---------- show and remove ----------

from contextlib import closing

from app import config, database, retriever


def _rows(table):
    with closing(database._connect()) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _add_with_summary(capsys):
    assert main(["add", "1706.03762"]) == 0
    row = database.get_paper("1706.03762")
    database.save_summary(row["id"], "{}", "gemini-x", "hash")
    capsys.readouterr()
    return row


def test_show_prints_details(tmp_data_dir, fake_arxiv, capsys):
    _add_with_summary(capsys)
    assert main(["show", "https://arxiv.org/abs/1706.03762v7"]) == 0
    out = capsys.readouterr().out
    assert "Attention Is All You Need" in out
    assert "arXiv 1706.03762" in out and "https://arxiv.org/abs/1706.03762" in out
    pdf_line = next(line for line in out.splitlines() if line.startswith("PDF:"))
    assert pdf_line.endswith("1706.03762.pdf")
    assert "Chunks:   1 covering pp.1-3, all embedded" in out
    assert "Summary:  saved" in out and "gemini-x" in out


def test_show_without_pdf_or_summary(tmp_data_dir, fake_arxiv, capsys):
    assert main(["add", "--no-download", "1706.03762"]) == 0
    capsys.readouterr()
    assert main(["show", "1706.03762"]) == 0
    out = capsys.readouterr().out
    assert "PDF:      not downloaded" in out
    assert "Chunks:   none" in out
    assert "Summary:  none yet" in out


def test_show_reports_a_missing_pdf_file(tmp_data_dir, fake_arxiv, capsys):
    assert main(["add", "1706.03762"]) == 0
    library.resolve_pdf_path(database.get_paper("1706.03762")["pdf_path"]).unlink()
    capsys.readouterr()
    assert main(["show", "1706.03762"]) == 0
    assert "PDF:      missing" in capsys.readouterr().out


@pytest.mark.parametrize("arxiv_id, message", [("2401.12345", "not in your library"), ("junk", "not a valid arXiv ID")])
def test_show_unknown_or_bad_id(tmp_data_dir, capsys, arxiv_id, message):
    assert main(["show", arxiv_id]) == 1
    assert message in capsys.readouterr().err


def test_remove_paper_deletes_everything(tmp_data_dir, fake_arxiv, capsys):
    row = _add_with_summary(capsys)
    pdf = library.resolve_pdf_path(row["pdf_path"])
    assert pdf.exists() and _rows("chunks") == 1 and _rows("embeddings") == 1 and _rows("summaries") == 1
    assert retriever.search("attention", top_k=3)                        # searchable before

    removed = library.remove_paper("1706.03762")
    assert removed["chunks"] == 1 and removed["summary"] and removed["pdf_deleted"] == pdf
    assert database.get_paper("1706.03762") is None
    assert (_rows("chunks"), _rows("embeddings"), _rows("summaries")) == (0, 0, 0)
    assert not pdf.exists()
    assert retriever.search("attention", top_k=3) == []                 # indexes noticed
    with pytest.raises(KeyError):
        library.remove_paper("1706.03762")
    assert database.delete_paper("1706.03762") is False


def test_remove_paper_can_keep_the_pdf(tmp_data_dir, fake_arxiv, capsys):
    row = _add_with_summary(capsys)
    removed = library.remove_paper("1706.03762", delete_pdf=False)
    assert removed["pdf_deleted"] is None and removed["pdf_kept"] == "kept as asked"
    assert library.resolve_pdf_path(row["pdf_path"]).exists()


def test_remove_never_deletes_a_pdf_outside_the_pdf_folder(tmp_data_dir, fake_arxiv, tmp_path, capsys):
    _add_with_summary(capsys)
    outside = tmp_path / "my_own_copy.pdf"
    outside.write_bytes(b"%PDF-1.4")
    database.set_pdf_path("1706.03762", str(outside))
    removed = library.remove_paper("1706.03762")
    assert removed["pdf_kept"] == "outside the library's PDF folder" and outside.exists()


def test_remove_keeps_a_pdf_another_paper_uses(tmp_data_dir, fake_arxiv, capsys):
    row = _add_with_summary(capsys)
    other = Paper(arxiv_id="2401.12345", title="Other", authors=["X"], abstract="",
                  published="2024-01-01", pdf_url="u", primary_category="cs.CL")
    database.add_paper(other)
    database.set_pdf_path("2401.12345", row["pdf_path"])
    removed = library.remove_paper("1706.03762")
    assert removed["pdf_kept"] == "another paper uses it"
    assert library.resolve_pdf_path(row["pdf_path"]).exists()


def test_remove_command_with_yes(tmp_data_dir, fake_arxiv, capsys):
    _add_with_summary(capsys)
    assert main(["remove", "1706.03762", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "✓ removed [1706.03762] (1 chunks, summary, PDF)" in out
    assert database.get_paper("1706.03762") is None


@pytest.mark.parametrize("answer, removed", [("y", True), ("YES", True), ("n", False), ("", False)])
def test_remove_command_asks_first(tmp_data_dir, fake_arxiv, capsys, answer, removed):
    from app.main import build_parser, cmd_remove
    _add_with_summary(capsys)
    args = build_parser().parse_args(["remove", "1706.03762"])
    prompts = []
    code = cmd_remove(args, read=lambda prompt: prompts.append(prompt) or answer)
    assert prompts == ["Remove? [y/N] "]
    assert (database.get_paper("1706.03762") is None) == removed
    assert code == (0 if removed else 1)
    if not removed:
        assert "Nothing removed." in capsys.readouterr().out


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_remove_command_ctrl_d_means_no(tmp_data_dir, fake_arxiv, capsys, error):
    from app.main import build_parser, cmd_remove
    _add_with_summary(capsys)

    def read(prompt):
        raise error

    assert cmd_remove(build_parser().parse_args(["remove", "1706.03762"]), read=read) == 1
    assert database.get_paper("1706.03762") is not None


def test_remove_command_refuses_without_a_terminal(tmp_data_dir, fake_arxiv, monkeypatch, capsys):
    _add_with_summary(capsys)
    monkeypatch.setattr("app.main._is_interactive", lambda: False)
    assert main(["remove", "1706.03762"]) == 1
    assert "add --yes" in capsys.readouterr().err
    assert database.get_paper("1706.03762") is not None


def test_remove_command_keep_pdf_and_bad_ids(tmp_data_dir, fake_arxiv, capsys):
    row = _add_with_summary(capsys)
    code = main(["remove", "1706.03762", "2401.12345", "junk", "1706.03762", "-y", "--keep-pdf"])
    captured = capsys.readouterr()
    assert code == 1                                                      # some IDs failed
    assert "✗ 2401.12345: 2401.12345 is not in your library" in captured.err
    assert "✗ junk: not a valid arXiv ID" in captured.err
    assert captured.out.count("✓ removed [1706.03762]") == 1            # duplicate ID removed once
    assert "PDF kept: kept as asked" in captured.out
    assert library.resolve_pdf_path(row["pdf_path"]).exists()


def test_remove_command_with_only_unknown_ids(tmp_data_dir, capsys):
    assert main(["remove", "2401.12345", "-y"]) == 1
    assert "This removes" not in capsys.readouterr().out


def test_show_counts_chunks_without_embeddings(tmp_data_dir, fake_arxiv, capsys):
    assert main(["add", "1706.03762"]) == 0
    with closing(database._connect()) as conn, conn:
        conn.execute("DELETE FROM embeddings")
    capsys.readouterr()
    assert main(["show", "1706.03762"]) == 0
    assert "1 not embedded yet (run: chunk 1706.03762)" in capsys.readouterr().out
