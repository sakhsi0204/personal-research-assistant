# Personal Research Assistant

A **research assistant for scientific papers**. Search arXiv, build a personal library of papers, and ask questions across them. Every answer cites the exact page it came from.

Retrieval runs **locally** (parsing, embeddings, hybrid search, reranking). Only the top few passages are sent to **Gemini**, which writes the answer grounded in them.

Retrieval quality is **measured, not assumed**: the project includes a hand-built question benchmark and reports retrieval and answer-quality numbers for every configuration.

> 🚧 **Work in progress.** This README describes the finished project. See [Roadmap](#roadmap) for what is built so far.

---

## Features

- **arXiv search:** find papers by keyword, author or arXiv ID and add them to your library in one step.
- **Paper library:** stores metadata (title, authors, abstract, date, arXiv ID) in SQLite with no duplicates.
- **PDF parsing:** extracts text page by page with PyMuPDF and keeps page numbers for citations.
- **Page-aware chunking:** splits text into overlapping chunks of whole sentences, measured with the embedding model's own tokenizer. Chunk size is automatic: the largest chunk that every model reading it can take whole (445 tokens with the default models: the reranker reads 512 tokens for question + chunk), so switching models never produces chunks that get cut off. PDF ligatures (ﬁ, ﬂ) are expanded so words like "ﬁne-tuning" stay searchable. Each chunk is tagged with its paper and page range. Words split across lines by hyphenation are rejoined.
- **Hybrid retrieval:** BM25 keyword search plus dense embedding search (FAISS), merged with Reciprocal Rank Fusion.
- **Reranking:** a local cross-encoder re-orders the top results for precision.
- **Cited answers:** answers are generated only from retrieved passages, with `[paper, page]` citations you can check.
- **Questions across papers:** ask comparison questions over several papers, e.g. *"How do these papers handle positional encoding?"*
- **Structured summaries:** problem, method, key results and limitations for each paper.
- **Gemini for generation:** answers and summaries come from Gemini, prompted to use only the retrieved passages.
- **Evaluation benchmark:** a question set with known answers and source pages, used to compare retrieval and generation setups.
- **Streamlit dashboard:** Search, Library and Ask tabs.

---

## Architecture

```mermaid
flowchart LR
    A[arXiv API] -->|metadata + PDF| B[SQLite library]
    B --> C[PDF parser<br/>PyMuPDF]
    C --> D[Page-aware chunker]
    D --> E1[BM25 index]
    D --> E2[Embeddings<br/>sentence-transformers]
    E2 --> E3[FAISS index]

    Q[User question] --> R1[BM25 search]
    Q --> R2[Dense search]
    E1 --> R1
    E3 --> R2
    R1 --> F[Rank fusion]
    R2 --> F
    F --> G[Cross-encoder reranker]
    G --> H[Prompt with<br/>top-k passages]
    H --> GM[Gemini API]
    GM --> ANS[Answer + page citations]
```

**Flow:**
1. **Ingest:** search arXiv, save metadata, download the PDF, extract text page by page, chunk it, and index the chunks (BM25 + FAISS). Each paper is indexed once and the index is saved to disk.
2. **Retrieve:** run the question through both keyword and dense search, merge the two result lists, and rerank the top candidates.
3. **Generate:** send the top passages to Gemini with instructions to answer **only** from them and to cite `[paper, page]` for each claim. If the passages don't contain the answer, it says so.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Paper source | `arxiv` (arXiv API) |
| Storage | SQLite |
| PDF parsing | PyMuPDF |
| Keyword search | `rank-bm25` (with Lucene's term weighting) |
| Embeddings | `sentence-transformers` (`BAAI/bge-small-en-v1.5`, 512-token input) |
| Vector index | FAISS (`IndexFlatIP`, cosine similarity) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Google Gemini (`google-genai`) |
| UI | Streamlit |
| Testing | pytest |

No LangChain or LlamaIndex: chunking, retrieval, fusion and prompting are written from scratch so every step is visible and testable.

---

## Project Structure

```
personal-research-assistant/
├── app/
│   ├── config.py            # settings loaded from .env
│   ├── arxiv_client.py      # search arXiv, fetch metadata
│   ├── database.py          # SQLite: papers, chunks, summaries
│   ├── library.py           # add a paper: fetch metadata, save, download PDF
│   ├── document_handler.py  # download PDFs, extract text page by page
│   ├── cleaner.py           # drop page headers/footers, author block, reference list
│   ├── chunker.py           # page-aware overlapping chunks
│   ├── embeddings.py        # sentence-transformers wrapper (vectors + token counts)
│   ├── vector_index.py      # FAISS index, rebuilt from the database when it changes
│   ├── retriever.py         # BM25, hybrid fusion (RRF), reranking
│   ├── reranker.py          # cross-encoder that re-scores the best candidates
│   ├── llm.py               # Gemini client: retries, error messages, model listing
│   ├── rag.py               # retrieve → prompt → cited answer
│   ├── summarizer.py        # structured paper summaries
│   └── main.py              # command-line entry point
├── dashboard/
│   └── streamlit_app.py     # Search / Library / Ask tabs
├── eval/
│   ├── questions.jsonl      # benchmark: question, answer, paper, page
│   ├── run_eval.py          # runs every configuration, writes results
│   └── results/
├── tests/                   # pytest unit tests
├── data/                    # (gitignored) PDFs, FAISS indexes, database
├── .env.example
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/sakhsi0204/personal-research-assistant.git
cd personal-research-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then add your Gemini API key
```

Get a free API key from [Google AI Studio](https://aistudio.google.com/), then check it works:

```bash
python -m app.main models --check   # sends one tiny prompt to GEMINI_MODEL
python -m app.main models           # lists the models your key can use
```

Gemini model names change over time (older ones are retired for new users), so pick one from that list. A Flash-Lite model is the default: in testing it answered from retrieved passages as well as larger Flash models, about 5-10x faster.

### Configuration (`.env`)

```ini
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash-lite   # `python -m app.main models` lists what your key can use
GEMINI_THINKING_LEVEL=        # optional: low / high (empty = model default)
ANSWER_THINKING_LEVEL=low     # thinking for `ask` answers (empty = use GEMINI_THINKING_LEVEL)
PASSAGES_PER_PAPER=4          # `ask --papers A B ...`: passages from each paper
MAX_COMPARE_PAPERS=8          # most papers one question can cover

EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
CHUNK_SIZE=auto               # tokens; auto = largest chunk every model reads whole (max 512)
CHUNK_OVERLAP=auto            # tokens; auto = 20% of the chunk size
TOP_K=5

RETRIEVAL_CANDIDATES=30       # chunks each method (keywords, meaning) proposes
RERANK_CANDIDATES=20          # best fused candidates the reranker re-scores
RRF_K=60                      # Reciprocal Rank Fusion constant
RERANK_QUERY_TOKENS=64        # room kept for the question in the reranker
```

---

## Usage

### Command line

```bash
# Search arXiv (plain words must all match; arXiv syntax like ti:, au:, "phrases" also works)
python -m app.main search "retrieval augmented generation"
python -m app.main search 'ti:attention AND au:vaswani' -n 5
# Results open one at a time, best match first:
#   [n]ext  [p]revious  [a]dd to library  [q]uit   (--all prints a plain list instead)

# Add papers by arXiv ID or URL (downloads, parses, indexes); safe to repeat
python -m app.main add 1706.03762 https://arxiv.org/abs/2005.11401
python -m app.main add 1706.03762 --no-download   # metadata only

# List the library
python -m app.main list

# Search your library: keywords + meaning, then reranked (optionally only some papers)
python -m app.main find "why are dot products scaled" -k 5
python -m app.main find "dropout rate" --papers 1706.03762 --full
python -m app.main find "dropout rate" --mode dense --no-rerank   # compare: meaning only, no reranker

# Inspect or rebuild a paper's chunks and embeddings (adding a paper does this automatically)
python -m app.main chunks 1706.03762 --limit 5
python -m app.main chunk            # re-chunk every paper, e.g. after changing CHUNK_SIZE

# Ask a question across the whole library (cited answer + the pages it used)
python -m app.main ask "Why does the Transformer scale dot products by 1/sqrt(d_k)?"
python -m app.main ask "What dropout rate was used?" -v --show-sources   # timings, extra search queries, every passage sent
python -m app.main ask "what detects memorisation earlier than fmem?" --rewrite   # no answer? let Gemini rewrite the search first

# Ask about specific papers only
python -m app.main ask "Which optimizer does each paper use?" --papers 1706.03762 2005.11401
#   each paper is searched on its own (4 passages each) and the answer covers them one by one

# Summarise a paper (planned: roadmap 12)
python -m app.main summarize 1706.03762
```

Example answer (real output):

```
$ python -m app.main ask "what dropout rate was used when training the transformer?"
- For the base model, a dropout rate of Pdrop = 0.1 was used [1][2].
- The Transformer (big) model trained for English-to-French used a dropout rate of Pdrop
  = 0.1 instead of 0.3 [2].

Sources:
  [1] Attention Is All You Need, pp.7-8  (arXiv 1706.03762)
  [2] Attention Is All You Need, p.8  (arXiv 1706.03762)
```

Every `[n]` is checked against the passages that were actually sent: a number that wasn't sent is flagged with a warning, as is an answer with no citations. If the passages don't contain the answer, Gemini is told to say so, and the CLI prints *"Your papers don't seem to answer this question."* instead of an answer from Gemini's own memory.

### Dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

- **Search:** query arXiv and add papers with one click.
- **Library:** browse saved papers and their summaries.
- **Ask:** chat with the library; each answer shows its cited passages.

### Evaluation

```bash
python -m eval.run_eval
```

### Tests

```bash
pytest
```

Tests use a temporary data folder and a generated PDF, so they need no network and never touch your real library.

---

## Evaluation

The benchmark (`eval/questions.jsonl`) holds hand-written questions over a fixed set of papers. Each question records its correct answer and the page that answer is on.

**Metrics**
- **Recall@5:** does the correct page appear in the top 5 retrieved chunks?
- **MRR:** how high does the first correct chunk rank?
- **Faithfulness:** is every claim in the answer supported by the retrieved passages?
- **Answer correctness:** does the answer match the reference answer?
- **Latency:** seconds per question, end to end.

**Results** *(filled in as experiments run)*

| Retrieval setup | Recall@5 | MRR |
|---|---|---|
| TF-IDF (baseline) | — | — |
| BM25 | — | — |
| Dense (MiniLM + FAISS) | — | — |
| Hybrid (BM25 + dense, RRF) | — | — |
| Hybrid + reranker | — | — |

**Does retrieval help?** The same questions go to Gemini three ways:

| Answering setup | Faithfulness | Correctness | Tokens / question | Latency |
|---|---|---|---|---|
| Gemini alone (no paper text) | — | — | — | — |
| Gemini + full paper in prompt | — | — | — | — |
| Gemini + RAG (top-5 passages) | — | — | — | — |

Ablations: embedding model (`all-MiniLM-L6-v2` vs `bge-small-en-v1.5`), chunk size (128 / 256 / 384 / 510 tokens), query prefix on/off, and top-k (3 / 5 / 10).

---

## Design Decisions

- **Why RAG when Gemini already knows a lot?** On its own, Gemini may not know a recent or niche paper, and it recalls details (numbers, hyperparameters) unreliably. With RAG it reads the actual text, and every claim can be checked against a cited page.
- **Why RAG instead of pasting the whole paper into the prompt?** Gemini's context window can hold one full paper, but not a whole library on every question. Retrieval picks the right passages across many papers and keeps each prompt small, fast and cheap. The benchmark compares the two approaches directly.
- **Why clean the text before chunking?** Before cleaning, 26% of chunks were reference lists or author/affiliation blocks, and they filled 22% of the top-5 places in search results: a reference list is packed with paper titles, so it matches almost any question's keywords while answering none. The cleaner removes repeated page headers and footers, everything before the Abstract heading except the title, and the reference list. For a numbered list it ends at the last entry; otherwise at the last year followed by a long stretch without one, so appendices after the references are kept. Results: noise-like chunks fell to 11% and noise in the top 5 to 10%. On the 15-question retrieval check, top-5 hits stayed at 12/15 and MRR went from 0.61 to 0.55. The misleading "fmem" question rose from rank 19 to 6 (17 to 4 in US spelling), while one question about the abstract fell out of the top 5 because its chunk boundaries moved. Keeping the title matters: without it the reranker scored that abstract chunk 0.59 instead of 1.53. `chunk_paper(..., clean=False)` builds chunks from the raw text for comparison.
- **Why is chunk size tied to the embedding model?** An embedding model reads a fixed number of tokens and silently ignores the rest, so a chunk longer than that is only partly searchable. Chunks are measured with the model's own tokenizer and default to its full limit; bigger isn't automatically better (one vector for a long passage gets blurry, and citations get vague), so the best size is measured in the benchmark.
- **Why hybrid retrieval?** BM25 catches exact terms (model names, equations, acronyms) that embeddings miss. Embeddings catch paraphrases that BM25 misses. Fusing the two beats either alone, and the benchmark measures by how much.
- **Why Lucene's BM25 weighting?** The `rank-bm25` default gives a word that appears in more than half the chunks a negative weight, so a chunk containing a common but relevant word ("attention" in a library of transformer papers) scored below chunks without it. Lucene's formula is always positive.
- **Why is question rewriting opt-in (`--rewrite`)?** A question's wording can mislead search: in *"what detects memorisation earlier than fmem?"* the most specific word is "fmem", so passages about fmem won, while the answer ("score divergence and basin volume") shares almost no words with the question. Keyword and embedding search both measure similarity, not "does this answer it", so both missed. `--rewrite` sends the question with the papers' titles and abstracts to Gemini, which writes three search queries in the papers' terms; every query is searched and each passage keeps its best reranker score. It rescued that question, but only because the answer is in the abstract, so Gemini could read it there and search for it. Abstracts don't mention the details RAG is mostly for (hyperparameters, datasets, ablations), so it stays off by default and `ask` suggests it when no answer is found. It costs one extra request (about 1–2 s), and the benchmark (13) will test it on questions answered only in a paper's body. Separately, keyword search treats British and American spellings as the same word, and a question with British spellings is also searched in American spelling (the embedding model and reranker don't treat them as equal). Full stemming was tried and made keyword search worse, because it merges words that mean different things in papers (retriever/retrieval, encoder/encoding).
- **How is the answer prompt built?** It follows the providers' published guidance for answering from documents. A system instruction sets the role and holds numbered rules and output format in tagged sections. Each passage goes in its own `<passage number=… paper=… arxiv=… pages=…>` block, with the question *after* the passages. Passage text is escaped so it can't close its tag or pose as the question, and the rules say to ignore instructions inside passages. The key rule is what counts as answerable. Questions often use other words than the paper (a metric's symbol, a synonym, "earlier than X"), so Gemini is told to connect them and say what link it relied on, and to reply "not found" only when *no* passage is relevant. Answers also get a little thinking (`ANSWER_THINKING_LEVEL=low`). Without it, flash-lite refused *"what detects memorization earlier than fmem?"* even when the abstract passage saying "score divergence and basin volume … before the first memorized sample appears" was in front of it; with it, it answers. On an 8-answerable / 5-unanswerable check, answers went from 6/8 to 7/8 (the remaining miss is a correct but incomplete answer), all 5 refusals held, and no answer cited a passage it wasn't given. Thinking costs about 2 s per answer.
- **Why search each paper separately for multi-paper questions?** With one shared top 5, one paper can take every place. Asked "which optimizer does each paper use?" about the Transformer and RAG papers, the RAG paper got passages that didn't mention its optimizer, and the answer said it wasn't covered; in two of six comparison questions a paper got no passages at all. With two or more `--papers`, each paper is searched on its own and gives 4 passages (`PASSAGES_PER_PAPER`); the prompt lists the papers in scope, and Gemini answers one line per paper, saying when a paper's passages don't address the question, then compares them if asked. On those six questions (13 paper slots), cited papers went from 10/13 to 12/13 (3 passages each gave 11/13, 5 gave no gain over 4). The remaining gap is RAG's "limitations", which that paper doesn't have a section on. A note is printed when a paper ends up uncited. At most 8 papers per question (`MAX_COMPARE_PAPERS`) keeps the prompt a sensible size.
- **Why a reranker?** First-stage retrieval is tuned for recall. A cross-encoder reads the question and each passage together, which is far more accurate at choosing the final top 5.
- **Why run retrieval locally?** Embedding and searching papers on your own machine costs nothing, and only the few passages needed for an answer are sent to the API.
- **Why no framework?** Each step is small enough to write directly, which keeps it easy to debug, test and explain.

---

## Limitations

- Text extraction only: figures, tables and equations rendered as images are not understood.
- Answers and summaries need internet access and a Gemini API key, and are subject to the free tier's rate limits.
- Citations are checked to exist, not yet to be *supported*: a citation can point to a real passage that doesn't actually back the sentence. The benchmark (13) measures how often this happens.
- Each CLI command loads the search models from scratch (about 5 s); the dashboard keeps them loaded.
- Scanned PDFs without a text layer need OCR, which is not included.
- Noise removal (6b) uses layout rules, not a trained model: an unusual layout can leave noise in (a table of contents in an appendix, acknowledgements) or, rarely, cut real text. When unsure it keeps text, and if it would remove more than 60% of a paper it does nothing.

---

## Roadmap

| # | Component | Status |
|---|---|---|
| 1 | PDF download and page-by-page text extraction | ✅ Done |
| 2 | SQLite paper storage (basic schema) | ✅ Done |
| 3 | Keyword search (TF-IDF prototype) | ✅ Done, to become the BM25 half of hybrid search |
| 4 | Project cleanup: config, `.env`, requirements, `data/` folder | ✅ Done |
| 5 | arXiv search client and extended database schema | ✅ Done |
| 6 | Page-aware chunking | ✅ Done |
| 6b | Remove noise from chunks: page headers/footers, author block, reference lists | ✅ Done: noise-like chunks 26% → 11%, noise in top-5 results 22% → 10% |
| 7 | Dense embeddings and FAISS index (saved to disk) | ✅ Done: `find` searches the library by meaning |
| 8 | Hybrid retrieval (BM25 + dense + RRF) and reranker | ✅ Done: `find` uses hybrid + reranker by default |
| 9 | Gemini client wrapper | ✅ Done: retries, clear errors, `models --check` |
| 10 | RAG answers with page citations | ✅ Done: `ask` answers with checked `[n]` citations and says when the papers don't answer |
| 11 | Questions across several papers | ✅ Done: `ask --papers A B ...` searches each paper separately and answers paper by paper |
| 12 | Structured summaries | ⬜ |
| 13 | Evaluation benchmark and results | ⬜ |
| 14 | Command-line interface (`main.py`) | 🟡 Started: `search`, `add`, `list`, `find`, `chunk(s)`, `ask`, `models` work; `summarize` to come |
| 15 | Streamlit dashboard | ⬜ |
| 16 | pytest suite | 🟡 Started: covers all existing modules; grows with each step |

---

## Author

**Sakshi Gautam**
