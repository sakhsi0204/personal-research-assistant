# Personal Research Assistant

A **research assistant for scientific papers**. Search arXiv, build a personal library of papers, and ask questions across them. Every answer cites the exact page it came from.

Retrieval runs **locally** (parsing, embeddings, hybrid search, reranking). Only the top few passages are sent to **Gemini**, which writes the answer grounded in them.

Retrieval quality is **measured, not assumed**: the project includes a hand-built question benchmark and reports retrieval and answer-quality numbers for every configuration.

---

## Features

- **arXiv search:** find papers by keyword, author or arXiv ID and add them to your library in one step.
- **Paper library:** stores metadata (title, authors, abstract, date, arXiv ID) in SQLite with no duplicates; papers can be inspected (`show`) and removed with everything derived from them (`remove`).
- **PDF parsing:** extracts text page by page with PyMuPDF and keeps page numbers for citations.
- **Page-aware chunking:** splits text into overlapping chunks of whole sentences, measured with the embedding model's own tokenizer. Chunk size is automatic: the largest chunk that every model reading it can take whole (445 tokens with the default models: the reranker reads 512 tokens for question + chunk), so switching models never produces chunks that get cut off. PDF ligatures (ﬁ, ﬂ) are expanded so words like "ﬁne-tuning" stay searchable. Each chunk is tagged with its paper and page range. Words split across lines by hyphenation are rejoined.
- **Hybrid retrieval:** BM25 keyword search plus dense embedding search (FAISS), merged with Reciprocal Rank Fusion.
- **Reranking:** a local cross-encoder re-orders the top results for precision.
- **Cited answers:** answers are generated only from retrieved passages, with `[paper, page]` citations you can check.
- **Questions across papers:** ask comparison questions over several papers, e.g. *"How do these papers handle positional encoding?"*
- **Structured summaries:** problem, method, key results and limitations for each paper, every point with the pages it comes from; saved, and rewritten only when the paper's text or the prompt changes.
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
├── .streamlit/config.toml   # dashboard theme (colours, fonts)
├── dashboard/
│   ├── streamlit_app.py     # Ask / Library / Search tabs
│   ├── helpers.py           # text shown in the dashboard (pure, unit-tested)
│   └── style/               # dashboard stylesheet (tokens, base, console.css)
├── eval/
│   ├── questions.jsonl      # hand-written benchmark: question, reference answer, paper, quoted evidence + page
│   ├── qasper.jsonl         # questions imported from QASPER (built by import_qasper.py)
│   ├── import_qasper.py     # builds the benchmark library and imports QASPER
│   ├── bench_library.py     # points the app at the benchmark library (data/benchmark/)
│   ├── benchmark.py         # loads/validates questions, evidence matching, metrics
│   ├── run_retrieval.py     # retrieval methods and ablations
│   ├── run_answers.py       # answering setups, LLM judge
│   └── results/             # JSON results and every answer and grade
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
GEMINI_TIMEOUT=120            # seconds to wait for one Gemini response before retrying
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

# List the library, see one paper in detail, remove papers
python -m app.main list
python -m app.main show 1706.03762        # authors, abstract, PDF, chunks, saved summary
python -m app.main remove 2005.11401      # asks first; also deletes its chunks, embeddings, summary and PDF
python -m app.main remove 2005.11401 --keep-pdf -y   # keep the PDF file, don't ask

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

# Structured summary: problem, method, key results, limitations, each point with its pages
python -m app.main summarize 1706.03762            # saved after the first run; --refresh writes a new one
python -m app.main summarize 1706.03762 2005.11401 --json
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

Opens at http://localhost:8501. The search models load once per server, so questions after the first skip the CLI's ~5 s start-up.

- **Ask** (opens first): chat with the library, or with chosen papers. Each answer's `[n]` citations point into a sources list with page numbers. Options set the number of passages, Gemini query rewriting, and whether to show passages that weren't cited.
- **Library:** filter saved papers; summarize, rewrite a summary, or remove a paper (asks first).
- **Search:** query arXiv and add a result with one click; it is downloaded, chunked and indexed.

The look lives in `.streamlit/config.toml` (Streamlit's theme: colours and fonts) and `dashboard/style/` (the stylesheet the app loads). Amber marks you and the main action; blue marks what the system measured (IDs, pages, citations, timings).

### Evaluation

```bash
python -m eval.import_qasper                # once: build the benchmark library + import QASPER questions (~2 min)
python -m eval.run_retrieval                # retrieval methods compared (no API calls, ~1 min)
python -m eval.run_retrieval --ablations    # + embedding model, chunk size, query prefix (~6 min)
python -m eval.run_retrieval --rewrite      # + Gemini query rewriting (one request per question)
python -m eval.run_answers                  # Gemini alone vs whole paper vs RAG, LLM-judged (~550 requests, resumable)
python -m eval.run_answers --report         # print the answer tables from saved results
```

The benchmark has its own library in `data/benchmark/`; your papers and index are never used or changed. Ablations run on a temporary copy of it. The free Gemini tier allows 500 requests a day: when that runs out, `run_answers` stops, keeps everything, and continues where it left off when run again.

### Tests

```bash
pytest
```

Tests use a temporary data folder and a generated PDF, so they need no network and never touch your real library.

---

## Evaluation

The benchmark has two question sets and its own library of 30 papers (`data/benchmark/`), so results don't change when you add papers to your own library.

**1. Hand-written questions** (`eval/questions.jsonl`): 54 questions over the 4 papers of the original library: 48 answerable (12–14 per paper, spread over the body and appendices) and 6 that the papers don't answer. Each has a reference answer and exact quotes with their page; a check confirms every quote is on its page. Written before any experiment and not changed after seeing results. They search the **whole library**. Weakness: written while reading the papers, they reuse the papers' wording, which favours keyword search.

**2. QASPER** (`eval/qasper.jsonl`): 82 questions (75 answerable, 7 unanswerable) about 25 NLP papers, imported from the test split of [QASPER](https://allenai.org/data/qasper) (Dasigi et al., *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers*, NAACL 2021; CC BY 4.0). Its questions were written by NLP practitioners who had read **only the title and abstract**, and answered by others from the full text with highlighted evidence, so they don't copy the paper's wording. `python -m eval.import_qasper` picks papers with a fixed seed (up to 4 questions each), keeps only questions whose annotators agree on whether the paper answers them, and keeps evidence sentences found in our text of the PDF (205 of 217 were; 80 of 81 answerable questions had evidence found). As in QASPER, each question searches **only its own paper**, like `ask --papers ID`. One sampled paper ended up with too few usable questions and stays in the library as an extra distractor.

A retrieved chunk is **relevant** if it contains an evidence quote. Matching ignores case, spacing, punctuation and ligatures, and also accepts 70% of a quote as one run of words (a quote cut by a chunk boundary) or 60% of its 4-word sequences (QASPER's text replaces citations with `BIBREF` placeholders, so the PDF's "[12]" interrupts an exact match). Checked against the library: real evidence scores 0.61–1.00 in its own paper and at most 0.06 in any other; no evidence sentence matches a chunk of another paper.

**Metrics**
- **Recall@k:** share of questions with a relevant chunk in the top k. **Hit@1** is Recall@1.
- **MRR@10:** mean of 1 / rank of the first relevant chunk (0 if not in the top 10).
- **Correctness:** an LLM judge (the same Gemini model, temperature 0, structured output) grades each answer *correct / partial / wrong* against the reference answer(s) and the evidence. It sees one question's answers together, unlabelled and shuffled, so it can't favour a setup. Refusals are detected by code, not the judge.
- **Cites the evidence** (faithfulness check): share of correct answers whose citations include a passage or page containing the evidence. Decided by code.
- **Latency:** median seconds per question; for RAG, search plus generation.

### Retrieval

Benchmark library: 30 papers, 718 chunks.

**QASPER** (75 answerable questions, each searching its own paper):

| Retrieval setup | Hit@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Median latency |
|---|---|---|---|---|---|---|
| TF-IDF (baseline) | 0.29 | 0.53 | 0.72 | 0.88 | 0.46 | — |
| BM25 | 0.32 | 0.57 | 0.71 | 0.88 | 0.49 | 2 ms |
| Dense (bge-small + FAISS) | 0.37 | 0.67 | 0.75 | 0.83 | 0.54 | 19 ms |
| Hybrid (BM25 + dense, RRF) | **0.44** | 0.65 | 0.72 | 0.89 | 0.57 | 20 ms |
| **Hybrid + reranker (default)** | 0.41 | **0.69** | **0.81** | **0.96** | **0.59** | 259 ms |
| Hybrid + reranker, wider pool¹ | 0.41 | 0.69 | 0.81 | 0.96 | 0.59 | — |

**Hand-written** (48 answerable questions, each searching the whole library):

| Retrieval setup | Hit@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Median latency |
|---|---|---|---|---|---|---|
| TF-IDF (baseline) | 0.54 | 0.75 | 0.81 | 0.85 | 0.65 | — |
| BM25 | **0.58** | **0.81** | **0.88** | **0.96** | **0.71** | 2 ms |
| Dense (bge-small + FAISS) | 0.33 | 0.58 | 0.65 | 0.71 | 0.46 | 19 ms |
| Hybrid (BM25 + dense, RRF) | 0.40 | 0.69 | 0.81 | 0.88 | 0.55 | 21 ms |
| **Hybrid + reranker (default)** | 0.56 | 0.77 | 0.79 | 0.90 | 0.67 | 280 ms |
| Hybrid + reranker, wider pool¹ | 0.56 | 0.77 | 0.79 | 0.90 | 0.67 | — |

¹ Each method's own top 3 always reach the reranker, besides the fused top 20.

**What this shows:**
- **On QASPER's natural questions, the default pipeline is the best retriever,** and dense search beats keyword search (MRR 0.54 vs 0.49). The answer chunk is in the top 5 for 81% of questions and in the top 10 for 96%. This is what the hybrid design was for: people ask in their own words.
- **On the hand-written questions, plain BM25 is best** (MRR 0.71 vs 0.67), because those questions reuse the papers' own terms. The two sets together show why both halves are needed: neither keyword nor dense search wins on both. The default is best on QASPER; on the hand-written set it is 4 points behind BM25 on MRR and 9 on Recall@5.
- **Dense search alone is weak on the hand-written set** (0.65 Recall@5), and fusing it in pulls some of BM25's correct hits down; the reranker wins most of that back.
- **The reranker underrates long chunks.** It was trained on short web passages (MS MARCO, ~60 words); our chunks are ~260 words. Some chunks containing the answer word for word got scores like −5.9 and fell out of the top 10. That's also why the wider pool changed nothing: those chunks reached the reranker, which ranked them low.
- **`--rewrite` hurts on average** (measured on the hand-written set with the original 4-paper library: Recall@5 0.81 → 0.73, 2 questions fixed and 6 broken, all answered in a paper's body). It stays off by default and remains a fallback when `ask` finds nothing.
- **Top-k:** for the default, Recall@3 / 5 / 10 = 0.69 / 0.81 / 0.96 on QASPER, so k = 5 misses about one answer in six that k = 10 would find, at twice the prompt size.

**Ablations** (each on a temporary re-chunked, re-embedded copy of the benchmark library; R@5 = Recall@5):

| Setup | Chunks | Avg words | QASPER dense R@5 | QASPER default R@5 | QASPER default MRR | Hand-written dense R@5 | Hand-written default R@5 | Hand-written default MRR |
|---|---|---|---|---|---|---|---|---|
| bge-small, auto chunks (445 tokens) **[default]** | 718 | 263 | **0.75** | 0.81 | **0.59** | 0.65 | 0.79 | 0.67 |
| bge-small, no query prefix | 718 | 263 | **0.76** | 0.81 | **0.59** | 0.65 | 0.79 | 0.68 |
| all-MiniLM-L6-v2, auto chunks (254 tokens) | 1250 | 145 | 0.68 | 0.83 | **0.59** | 0.67 | **0.85** | **0.74** |
| bge-small, 128-token chunks | 2468 | 69 | 0.55 | 0.64 | 0.47 | 0.62 | 0.79 | 0.66 |
| bge-small, 256-token chunks | 1242 | 147 | 0.69 | **0.84** | 0.56 | 0.67 | **0.85** | 0.72 |
| bge-small, 384-token chunks | 831 | 225 | 0.71 | 0.77 | 0.56 | **0.75** | 0.81 | 0.69 |

- **128-token chunks are clearly worse** on QASPER (0.64 vs 0.81 Recall@5): a 70-word chunk rarely holds enough context to match a question written from the abstract.
- **~250-token chunks** (MiniLM's auto size, or bge at 256) slightly raise Recall@5 on both sets but lower QASPER's MRR (0.56 vs 0.59). With one question worth 0.01–0.02, that's a wash, so the defaults stay.
- **bge-small beats MiniLM for dense search on QASPER** (0.75 vs 0.68), which supports the switch to bge (item 7). The query prefix makes no real difference.

### Answers: does retrieval help?

The same questions go to the same Gemini model (`gemini-3.5-flash-lite`, temperature 0, low thinking) three ways, on the 30-paper benchmark library. Hand-written questions search the **whole library** with RAG; QASPER questions search **their own paper**.

**Hand-written questions** (48 answerable, 6 unanswerable):

| Answering setup | Correct | Partial | Wrong | Refused | Cites the evidence | Refuses unanswerable | Median latency | Input tokens / question |
|---|---|---|---|---|---|---|---|---|
| Gemini alone (paper title only) | 48% | 6% | 27% | 19% | — | 3 of 6 | 1.3 s | 96 |
| Gemini + whole paper in the prompt | **100%** | 0% | 0% | 0% | 92% | 3 of 3² | 1.8 s | 19,517 |
| **Gemini + RAG (this app, 30-paper library)** | 90% | 0% | 10% | 0% | 88% | 3 of 6 | 2.6 s | **2,862** |

**QASPER questions** (75 answerable, 7 unanswerable):

| Answering setup | Correct | Partial | Wrong | Refused | Cites the evidence | Refuses unanswerable | Median latency | Input tokens / question |
|---|---|---|---|---|---|---|---|---|
| Gemini alone (paper title only) | 29% | 5% | 41% | 24% | — | 1 of 7 | 2.4 s | 96 |
| Gemini + whole paper in the prompt | **84%** | 1% | 15% | 0% | 92% | 1 of 7 | 2.3 s | 9,700 |
| **Gemini + RAG (this app, own paper)** | 73% | 5% | 21% | 0% | 84% | 0 of 7³ | 3.0 s | **2,783** |

² The three "unanswerable" questions about no particular paper have no paper to send.
³ Counts only the formal refusal. In prose, RAG said the passages don't cover the question for 5 of the 7.

- **Gemini alone isn't enough.** It gets 48% of the hand-written questions and 29% of QASPER's right, and answers wrongly with confidence 27% and 41% of the time. It knows the famous 2020 RAG paper but misremembers its numbers (EM 44.4 instead of 44.5); for newer or obscure papers it refuses or invents.
- **The whole paper in the prompt is the most accurate** (100% and 84%), at 6.8× and 3.5× RAG's input tokens. It only works when you already know which paper holds the answer and it fits the context window; it can't search a library.
- **RAG keeps most of that accuracy at a fraction of the cost:** 90% on hand-written questions while searching all 30 papers (43 of 48), and 73% on QASPER (55 of 75).
- **Where RAG loses on QASPER**, checked answer by answer for all 20 of its non-correct grades, and for each, where the evidence ranks in the app's search (the top 5 passages are sent):
  - 3: the judge was too harsh. One answer named exactly the reference's three systems (SEMAFOR, SLING, Stanford KBP), one listed the real annotation tools the reference only cites as QASPER `BIBREF` placeholders, and one was marked as contradicting the paper for naming the method in its own title. With those, RAG is at 77%.
  - 7: the whole paper got these wrong too, so the question or reference is the problem: two have contradictory references ("(1) Yes | (2) No"), one reference is only `BIBREF` placeholders, and the rest turn on how the question is read.
  - 4: the evidence wasn't among the passages sent (ranked 6th to 8th, or not in the top 10): a retrieval miss.
  - 6: the evidence *was* among the passages sent, and the answer still missed it: too vague, "the passages don't say", or the wrong number from the same passage (F1 0.9089 instead of the best system's 0.9320, from the passage ranked first). **On QASPER, reading the passages is as much the problem as finding them.**
- **On hand-written questions**, RAG's 5 misses were all retrieval misses: the evidence was outside the 5 passages sent (3 of them not in the top 10). Three answers said the passages didn't cover the question (true), and two used a neighbouring number from another table or setting (44.0 instead of 44.5; γ = 0.40 instead of 0.10).
- **Citations:** 88% and 84% of RAG's correct answers cite a passage containing the evidence quote. No answer cited a passage it wasn't given.
- **Unanswerable questions** are the weakest area. When the passages don't cover a question, the model usually says so in a sentence rather than replying with the formal refusal marker, so code counts it as answered (5 of 7 on QASPER). On hand-written questions, 3 of 6 got the formal refusal, 1 said in prose that the passages don't cover it, and 2 answered from passages on a nearby topic.

**A bug the run found and fixed:** 26 of the 405 answers (6%) contained tags echoed from the prompt's structure, such as `<papers_in_scope>`, sometimes misspelt (`</papers_in_space>`). The answer text is now cleaned before it is shown or checked for a refusal (`rag.clean_answer`, with tests). The saved results are from before the fix; the tags didn't change their content or grades.

**Caveats.** The judge is the same model that answers, which can bias it. All 25 non-correct RAG grades were checked by hand (3 too harsh, above); the other setups' grades were not re-checked. 123 answerable questions are enough to separate the setups but not small differences; treat gaps under ~5 points as noise. All answers and grades are in `eval/results/`; the earlier run on the 4-paper library is kept in `eval/results/v1_personal_library/`.

---

## Design Decisions

- **Why RAG when Gemini already knows a lot?** On its own, Gemini may not know a recent or niche paper, and it recalls details (numbers, hyperparameters) unreliably. With RAG it reads the actual text, and every claim can be checked against a cited page.
- **Why RAG instead of pasting the whole paper into the prompt?** Gemini's context window can hold one full paper, but not a whole library on every question. Retrieval picks the right passages across many papers and keeps each prompt small, fast and cheap. The benchmark compares the two: the whole paper was more accurate (84% vs 73% correct on QASPER, 100% vs 90% on the hand-written questions) at 3.5–6.8× the input tokens, and needs you to know which paper holds the answer.
- **Why clean the text before chunking?** Before cleaning, 26% of chunks were reference lists or author/affiliation blocks, and they filled 22% of the top-5 places in search results: a reference list is packed with paper titles, so it matches almost any question's keywords while answering none. The cleaner removes repeated page headers and footers, everything before the Abstract heading except the title, and the reference list. For a numbered list it ends at the last entry; otherwise at the last year followed by a long stretch without one, so appendices after the references are kept. Results: noise-like chunks fell to 11% and noise in the top 5 to 10%. On the 15-question retrieval check, top-5 hits stayed at 12/15 and MRR went from 0.61 to 0.55. The misleading "fmem" question rose from rank 19 to 6 (17 to 4 in US spelling), while one question about the abstract fell out of the top 5 because its chunk boundaries moved. Keeping the title matters: without it the reranker scored that abstract chunk 0.59 instead of 1.53. `chunk_paper(..., clean=False)` builds chunks from the raw text for comparison.
- **Why is chunk size tied to the embedding model?** An embedding model reads a fixed number of tokens and silently ignores the rest, so a chunk longer than that is only partly searchable. Chunks are measured with the model's own tokenizer and default to its full limit; bigger isn't automatically better (one vector for a long passage gets blurry, and citations get vague), so the best size is measured in the benchmark.
- **Why hybrid retrieval?** BM25 catches exact terms (model names, equations, acronyms) that embeddings miss; embeddings catch paraphrases that BM25 misses. The benchmark (13) shows both effects: on QASPER, whose questions were written from the abstract only, dense beats BM25 and hybrid + reranker is best (Recall@5 0.81, MRR 0.59); on the hand-written questions, which reuse the papers' terms, BM25 is best. Neither method alone wins on both; the default is best on QASPER and behind BM25 on the hand-written set (MRR 0.67 vs 0.71).
- **Why Lucene's BM25 weighting?** The `rank-bm25` default gives a word that appears in more than half the chunks a negative weight, so a chunk containing a common but relevant word ("attention" in a library of transformer papers) scored below chunks without it. Lucene's formula is always positive.
- **Why is question rewriting opt-in (`--rewrite`)?** A question's wording can mislead search: in *"what detects memorisation earlier than fmem?"* the most specific word is "fmem", so passages about fmem won, while the answer ("score divergence and basin volume") shares almost no words with the question. Keyword and embedding search both measure similarity, not "does this answer it", so both missed. `--rewrite` sends the question with the papers' titles and abstracts to Gemini, which writes three search queries in the papers' terms; every query is searched and each passage keeps its best reranker score. It rescued that question, but only because the answer is in the abstract, so Gemini could read it there and search for it. Abstracts don't mention the details RAG is mostly for (hyperparameters, datasets, ablations), so it stays off by default and `ask` suggests it when no answer is found. It costs one extra request (about 1–2 s), and the benchmark (13) tested it on questions answered in a paper's body: it lowered Recall@5 from 0.81 to 0.73 (2 questions fixed, 6 broken), so it stays opt-in. Separately, keyword search treats British and American spellings as the same word, and a question with British spellings is also searched in American spelling (the embedding model and reranker don't treat them as equal). Full stemming was tried and made keyword search worse, because it merges words that mean different things in papers (retriever/retrieval, encoder/encoding).
- **How is the answer prompt built?** It follows the providers' published guidance for answering from documents. A system instruction sets the role and holds numbered rules and output format in tagged sections. Each passage goes in its own `<passage number=… paper=… arxiv=… pages=…>` block, with the question *after* the passages. Passage text is escaped so it can't close its tag or pose as the question, and the rules say to ignore instructions inside passages. The key rule is what counts as answerable. Questions often use other words than the paper (a metric's symbol, a synonym, "earlier than X"), so Gemini is told to connect them and say what link it relied on, and to reply "not found" only when *no* passage is relevant. Answers also get a little thinking (`ANSWER_THINKING_LEVEL=low`). Without it, flash-lite refused *"what detects memorization earlier than fmem?"* even when the abstract passage saying "score divergence and basin volume … before the first memorized sample appears" was in front of it; with it, it answers. On an 8-answerable / 5-unanswerable check, answers went from 6/8 to 7/8 (the remaining miss is a correct but incomplete answer), all 5 refusals held, and no answer cited a passage it wasn't given. Thinking costs about 2 s per answer.
- **Why search each paper separately for multi-paper questions?** With one shared top 5, one paper can take every place. Asked "which optimizer does each paper use?" about the Transformer and RAG papers, the RAG paper got passages that didn't mention its optimizer, and the answer said it wasn't covered; in two of six comparison questions a paper got no passages at all. With two or more `--papers`, each paper is searched on its own and gives 4 passages (`PASSAGES_PER_PAPER`); the prompt lists the papers in scope, and Gemini answers one line per paper, saying when a paper's passages don't address the question, then compares them if asked. On those six questions (13 paper slots), cited papers went from 10/13 to 12/13 (3 passages each gave 11/13, 5 gave no gain over 4). The remaining gap is RAG's "limitations", which that paper doesn't have a section on. A note is printed when a paper ends up uncited. At most 8 papers per question (`MAX_COMPARE_PAPERS`) keeps the prompt a sensible size.
- **How are summaries made?** Unlike `ask`, a summary is written from the whole paper, not retrieved passages: a summary needs the whole argument, and one paper fits easily in Gemini's context (the largest here is ~33k tokens). The cleaned text (no headers, author block or reference list) is sent page by page in `<page number="n">` tags, and Gemini replies in a fixed JSON schema (structured output): problem, method, key results and limitations, each a list of points with the pages that support them. Pages not in the paper are removed and reported, a summary missing problem, method or results is rejected rather than saved, and limitations come only from what the paper says. The first prompt version returned no limitations for three of the four papers even though they state some (in a conclusion, a "broader impact" section or an appendix), so the prompt now says where to look. On the four papers every expected key fact was present, and all 17 numbers in the summaries (BLEU scores, AUCs, percentages) appear on the page their point cites. Summaries are saved in SQLite with a hash of the paper text and prompt version, so they are reused until either changes.
- **Why a reranker?** First-stage retrieval is tuned for recall. A cross-encoder reads the question and each passage together, which is far more accurate at choosing the final top 5.
- **Why run retrieval locally?** Embedding and searching papers on your own machine costs nothing, and only the few passages needed for an answer are sent to the API.
- **Why no framework?** Each step is small enough to write directly, which keeps it easy to debug, test and explain.

---

## Limitations

- Text extraction only: figures, tables and equations rendered as images are not understood.
- Answers and summaries need internet access and a Gemini API key, and are subject to the free tier's rate limits.
- Citations are checked to exist, not to be *supported*: a citation can point to a real passage that doesn't actually back the sentence. On the benchmark, 84–88% of correct RAG answers cited a passage containing the evidence.
- Wrong answers come from both finding and reading: on the hand-written questions every RAG miss was a passage that wasn't retrieved (the reranker underrates long chunks, see Evaluation); on QASPER, in 6 of the 10 misses specific to RAG the evidence was among the passages sent and the answer still missed it.
- When the passages don't cover a question, the model usually says so in prose instead of the formal refusal, so code-based refusal checks undercount (see Evaluation).
- Each CLI command loads the search models from scratch (about 5 s); the dashboard keeps them loaded.
- Scanned PDFs without a text layer need OCR, which is not included.
- Noise removal (6b) uses layout rules, not a trained model: an unusual layout can leave noise in (a table of contents in an appendix, acknowledgements) or, rarely, cut real text. When unsure it keeps text, and if it would remove more than 60% of a paper it does nothing.

---

## Build log

All components are built and tested.

| # | Component | Status |
|---|---|---|
| 1 | PDF download and page-by-page text extraction | ✅ Done |
| 2 | SQLite paper storage (basic schema) | ✅ Done |
| 3 | Keyword search (TF-IDF prototype) | ✅ Done: replaced by BM25 in hybrid search; kept as the baseline in the evaluation |
| 4 | Project cleanup: config, `.env`, requirements, `data/` folder | ✅ Done |
| 5 | arXiv search client and extended database schema | ✅ Done |
| 6 | Page-aware chunking | ✅ Done |
| 6b | Remove noise from chunks: page headers/footers, author block, reference lists | ✅ Done: noise-like chunks 26% → 11%, noise in top-5 results 22% → 10% |
| 7 | Dense embeddings and FAISS index (saved to disk) | ✅ Done: `find` searches the library by meaning |
| 8 | Hybrid retrieval (BM25 + dense + RRF) and reranker | ✅ Done: `find` uses hybrid + reranker by default |
| 9 | Gemini client wrapper | ✅ Done: retries, clear errors, `models --check` |
| 10 | RAG answers with page citations | ✅ Done: `ask` answers with checked `[n]` citations and says when the papers don't answer |
| 11 | Questions across several papers | ✅ Done: `ask --papers A B ...` searches each paper separately and answers paper by paper |
| 12 | Structured summaries | ✅ Done: `summarize` writes, checks and saves page-cited summaries |
| 13 | Evaluation benchmark and results | ✅ Done: 30-paper benchmark library, 54 hand-written + 82 QASPER questions; default retrieval best on QASPER (Recall@5 0.81); RAG 73% correct on QASPER and 90% on hand-written questions at 1/3.5 to 1/7 the tokens of the whole paper |
| 14 | Command-line interface (`main.py`) | ✅ Done: `search`, `add`, `list`, `show`, `remove`, `find`, `chunk(s)`, `ask`, `summarize`, `models` |
| 15 | Streamlit dashboard | ✅ Done: Ask, Library and Search tabs; models stay loaded between questions |
| 16 | pytest suite | ✅ Done: 612 tests over every module, the evaluation scripts and the dashboard (AppTest); real-model and real-PDF tests marked |

---

## Author

**Sakshi Gautam**
