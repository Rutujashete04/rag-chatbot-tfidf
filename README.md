# RAG Chatbot — Retrieval-Augmented Generation over Local Documents

Enhances a conversational chatbot with document-based question answering
using Retrieval-Augmented Generation: TF-IDF + FAISS retrieval over your
own PDF/TXT files, combined with a locally-hosted LLM (Ollama) for
grounded, context-aware generation.

Built for OS3 Infotech's AI Engineer Technical Evaluation (Set 2 - L2-01).

---

## Architecture

```
                        INGEST (one-time, or whenever docs change)
data/*.pdf, *.txt
       │
       ▼
┌─────────────────────┐
│ document_loader.py   │  Load PDF/TXT → split into overlapping chunks
└──────────┬────────────┘
           ▼
┌─────────────────────┐
│ vector_store.py       │  Fit TF-IDF vectorizer → build FAISS index
└──────────┬────────────┘
           ▼
    index_store/ (persisted: FAISS index + vectorizer + chunk metadata)


                        CHAT (every user turn)
User query
    │
    ▼
┌─────────────────────┐
│ vector_store.search() │  Embed query with same TF-IDF vectorizer,
│                        │  retrieve top-k similar chunks via FAISS
└──────────┬────────────┘
           ▼
┌─────────────────────┐
│ rag_chain.py           │  Format retrieved chunks into a context block
└──────────┬────────────┘
           ▼
┌─────────────────────┐
│ prompts.py             │  System prompt + context + history + input
└──────────┬────────────┘
           ▼
┌─────────────────────┐
│ llm_backend.py         │  ChatOllama generates a grounded answer
└──────────┬────────────┘
           ▼
┌─────────────────────┐
│ memory.py               │  Answer + question saved into session history
└─────────────────────┘
```

## Why This Design

**TF-IDF + FAISS instead of a neural embedding model.** TF-IDF requires
no model download and no GPU — the whole pipeline runs offline in
milliseconds, which matters for a fast demo. FAISS is used as the vector
store even though TF-IDF vectors are sparse: they're densified and
L2-normalized so an `IndexFlatIP` index can do cosine-similarity search
efficiently. This mirrors the TF-IDF embedding backend already used in
my Agentic RAG Document Assistant project, kept for the same reasons
there: no external dependency, fully deterministic, easy to explain.

**Separate `ingest` and `chat` commands.** Building the index is a
distinct, potentially slow step (especially for large document sets),
so it's decoupled from the interactive chat loop. This also mirrors how
a real deployment would work — you re-index when documents change, not
on every query.

**Context injected as a formatted, labeled block.** Each retrieved chunk
is tagged with its source filename, chunk index, and similarity score
before being inserted into the prompt. This lets the LLM (and the user,
via `/sources`) see exactly where an answer came from, which is what
makes the response "context-aware" rather than just another ungrounded
generation.

**Reused chatbot infrastructure from L1-01 (Aria).** The LLM backend
(`llm_backend.py`) and windowed conversation memory (`memory.py`) are
carried over unchanged from the Aria project. Only the prompt (now
context-aware) and a new retrieval step were added — showing that a
plain conversational chatbot and a RAG chatbot share almost all of their
plumbing; RAG is really just "retrieval, then the same generation
pipeline."

**Explicit "I don't know" instruction.** The system prompt tells the
model to say so when the retrieved context doesn't answer the question,
rather than falling back on the model's general knowledge — the core
discipline that makes RAG trustworthy rather than just "search-flavored
hallucination."

## Project Structure

```
rag-chatbot/
├── chatbot/
│   ├── __init__.py
│   ├── config.py           # Environment-based configuration
│   ├── document_loader.py   # PDF/TXT ingestion + chunking
│   ├── vector_store.py      # TF-IDF + FAISS vector store (build/search/save/load)
│   ├── prompts.py             # RAG-aware system prompt + ChatPromptTemplate
│   ├── llm_backend.py         # Ollama LLM instantiation + connection check
│   ├── memory.py               # Windowed conversation memory
│   ├── rag_chain.py             # Retrieval + generation pipeline
│   └── cli.py                     # `ingest` and `chat` commands
├── data/                     # Sample source documents (put your own here too)
│   ├── remote_work_policy.txt
│   └── onboarding_guide.txt
├── requirements.txt
├── .env.example
├── sample_queries_and_outputs.md
└── README.md
```

## Setup

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) installed
and running locally.

```bash
# 1. Pull the model (only needed once)
ollama pull llama3.2
ollama serve

# 2. Python environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env

# 4. Build the index from documents in data/
python -m chatbot.cli ingest

# 5. Start chatting
python -m chatbot.cli chat
```

To use your own documents: drop `.pdf` or `.txt` files into `data/`
(or point `DOCUMENTS_DIR` in `.env` at another folder), then re-run
`python -m chatbot.cli ingest` to rebuild the index.

**Chat commands:**
- Type any question and press Enter.
- `/sources` — show the chunks retrieved for your last question, with
  their similarity scores.
- `/clear` — reset conversation memory.
- `/exit` — quit.

## Example

See [`sample_queries_and_outputs.md`](./sample_queries_and_outputs.md)
for full example queries, including one that demonstrates the assistant
correctly declining to answer when the documents don't cover the topic,
and one demonstrating retrieval combined with conversational memory
across turns.

## Possible Extensions (for discussion in interview)

- Swap TF-IDF for a neural embedding model (e.g. `sentence-transformers`
  or Ollama's `nomic-embed-text`) for semantic (not just lexical) match.
- Add re-ranking of retrieved chunks with a cross-encoder for higher
  precision on ambiguous queries.
- Add multi-hop retrieval (as in my Agentic RAG Document Assistant) for
  questions that require combining facts from multiple chunks.
- Expose this pipeline through a REST API (natural pairing with L1-02's
  FastAPI pattern).
- Add BLEU/ROUGE-L evaluation against a labeled Q&A set, as I did in my
  Agentic RAG Document Assistant project, to measure answer quality
  quantitatively rather than just spot-checking.
