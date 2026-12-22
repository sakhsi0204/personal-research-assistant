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
- **Page-aware chunking:** splits text into overlapping chunks, each tagged with its paper and page.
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
| Keyword search | `rank-bm25` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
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
│   ├── chunker.py           # page-aware overlapping chunks
│   ├── embeddings.py        # sentence-transformers wrapper
│   ├── retriever.py         # BM25, dense, hybrid fusion, reranking
│   ├── llm.py               # Gemini client wrapper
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

Get a free API key from [Google AI Studio](https://aistudio.google.com/).

### Configuration (`.env`)

```ini
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=                 # any current Gemini model

EMBEDDING_MODEL=all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
CHUNK_SIZE=600                # tokens
CHUNK_OVERLAP=100
TOP_K=5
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

# Ask a question across the whole library
python -m app.main ask "Why does the Transformer scale dot products by 1/sqrt(d_k)?"

# Ask about specific papers only
python -m app.main ask "Compare their positional encodings" --papers 1706.03762 2104.09864

# Summarise a paper
python -m app.main summarize 1706.03762
```

Example answer:

```
The dot products are scaled because for large d_k they grow large in magnitude,
pushing the softmax into regions with extremely small gradients
[Attention Is All You Need, p.4].
```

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

Ablations: chunk size (300 / 600 / 1000 tokens) and top-k (3 / 5 / 10).

---

## Design Decisions

- **Why RAG when Gemini already knows a lot?** On its own, Gemini may not know a recent or niche paper, and it recalls details (numbers, hyperparameters) unreliably. With RAG it reads the actual text, and every claim can be checked against a cited page.
- **Why RAG instead of pasting the whole paper into the prompt?** Gemini's context window can hold one full paper, but not a whole library on every question. Retrieval picks the right passages across many papers and keeps each prompt small, fast and cheap. The benchmark compares the two approaches directly.
- **Why hybrid retrieval?** BM25 catches exact terms (model names, equations, acronyms) that embeddings miss. Embeddings catch paraphrases that BM25 misses. Fusing the two beats either alone, and the benchmark measures by how much.
- **Why a reranker?** First-stage retrieval is tuned for recall. A cross-encoder reads the question and each passage together, which is far more accurate at choosing the final top 5.
- **Why run retrieval locally?** Embedding and searching papers on your own machine costs nothing, and only the few passages needed for an answer are sent to the API.
- **Why no framework?** Each step is small enough to write directly, which keeps it easy to debug, test and explain.

---

## Limitations

- Text extraction only: figures, tables and equations rendered as images are not understood.
- Answers and summaries need internet access and a Gemini API key, and are subject to the free tier's rate limits.
- Scanned PDFs without a text layer need OCR, which is not included.

---

## Roadmap

| # | Component | Status |
|---|---|---|
| 1 | PDF download and page-by-page text extraction | ✅ Done |
| 2 | SQLite paper storage (basic schema) | ✅ Done |
| 3 | Keyword search (TF-IDF prototype) | ✅ Done, to become the BM25 half of hybrid search |
| 4 | Project cleanup: config, `.env`, requirements, `data/` folder | ✅ Done |
| 5 | arXiv search client and extended database schema | ✅ Done |
| 6 | Page-aware chunking | ⬜ |
| 7 | Dense embeddings and FAISS index (saved to disk) | ⬜ |
| 8 | Hybrid retrieval (BM25 + dense + RRF) and reranker | ⬜ |
| 9 | Gemini client wrapper | ⬜ |
| 10 | RAG answers with page citations | ⬜ |
| 11 | Questions across several papers | ⬜ |
| 12 | Structured summaries | ⬜ |
| 13 | Evaluation benchmark and results | ⬜ |
| 14 | Command-line interface (`main.py`) | 🟡 Started: `search`, `add`, `list` work |
| 15 | Streamlit dashboard | ⬜ |
| 16 | pytest suite | 🟡 Started: covers all existing modules; grows with each step |

---

## Author

**Sakshi Gautam**
