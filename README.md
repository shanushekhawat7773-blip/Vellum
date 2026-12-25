# Vellum

[![CI](https://github.com/shanushekhawat7773-blip/Vellum/actions/workflows/ci.yml/badge.svg)](https://github.com/shanushekhawat7773-blip/Vellum/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Cited course PDF reading workspace & retrieval evaluation lab.**

Upload course PDFs, ask questions in a calm archival-paper reading interface, verify every claim against its exact highlighted passage in the Source Folio, and measure which retrieval method actually performs best on your own documents—with zero invented metrics.

---

## Key Features

- **Archival Paper UI**: Two WCAG AA-checked themes (**Archival Paper** light & **Midnight Folio** dark), `Source Serif 4` answers, `Inter` UI chrome, `JetBrains Mono` tabular metrics, warm highlighter-pen passage highlighting, and lazy-loaded Evaluation Ledger (`58.18 kB` gzip initial JS).
- **Four Retrievers, One Interface (`BaseRetriever`)**:
  - `BM25Retriever` (`rank-bm25`, tenant-scoped index cache with tiny-corpus tie handling)
  - `DenseRetriever` (`sentence-transformers` + per-user ChromaDB collections)
  - `HybridRRFRetriever` (**hand-written** Reciprocal Rank Fusion, `k = 60`)
  - `HybridRerankRetriever` (Hybrid RRF + Cross-Encoder reranker)
- **Swappable LLM Backend**: Stream answers over SSE from **local Ollama** (e.g., `gemma4:latest` — zero data leaves your device) or **Google Gemini API** (external cloud, with an explicit UI disclosure banner whenever active).
- **Grounded Answers & Refusal**: Answers cite retrieved source numbers `[1]`, verified against the retrieved chunk set. When evidence is missing, Vellum replies `"I don't know based on the provided documents."`
- **From-Scratch Evaluation Lab**: Upload a CSV (`question,expected_file,expected_page,answerable`) to measure **Recall@5, MRR, refusal accuracy, citation accuracy, and p50/p95 latency**. Includes `scripts/run_experiments.py` to compare `250 / 500 / 1000`-token chunk sizes and emit real CSV tables, JSON details, and charts.
- **Token-Limit Awareness**: Checks chunk lengths against embedding and cross-encoder sequence limits (e.g., `all-MiniLM-L6-v2` caps at `256` tokens) and warns when text will be truncated.
- **Production-Minded Security**:
  - Argon2id password hashing + opaque session tokens stored only as **SHA-256 hashes** in SQLite.
  - `HttpOnly`, `SameSite=Lax` cookies (`Secure` in production, optional `COOKIE_SECURE` override for HTTP localhost testing).
  - Strict tenant isolation on SQL queries, ChromaDB collections, disk paths, and API ownership checks (`404` on cross-user access).
  - Bounded streaming uploads (`413` early abort on oversized PDFs/CSVs), `%PDF-` magic-byte checks, page limits, filename traversal sanitization, encrypted/corrupt/scanned PDF detection.
  - Prompt-injection boundary escaping (`<source>` tags) and privacy-safe structured JSON logs (never logs PDF text, questions, answers, passwords, or keys).
  - Sliding-window rate limiting on auth, uploads, chat, and evaluation routes.
  - Cascading delete removes disk PDF, SQLite rows, chunks, vectors, and cached BM25 index.

---

## Architecture

```text
React + TypeScript + Vite + Tailwind + Recharts (SPA)
   │  REST + SSE streaming (HttpOnly session cookie)
   ▼
FastAPI Backend (Python 3.11+)
   ├── Auth (Argon2id + SHA-256 sessions) & Rate Limiter
   ├── SQLite WAL (users, sessions, documents, chunks, conversations, messages, eval_runs)
   ├── Ingestion (PyMuPDF stream parse, scanned/corrupt detection, exact char offsets)
   ├── Token-Aware Chunker (250 / 500 / 1000 tokens + model truncation warnings)
   ├── Retrievers: BM25 · Dense · Hybrid RRF · Hybrid + Reranker
   ├── Answer Engine: Ollama (local) | Gemini API (external)
   └── Evaluation Runner: hand-written Recall@5, MRR, Refusal, Citation, Latency
```

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
```
- **Local / Private (default)**: set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=gemma4:latest` (or any model pulled in Ollama).
- **Cloud (Gemini)**: set `LLM_PROVIDER=gemini` and provide `GEMINI_API_KEY`.

### 2. Backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# Optional: enable live dense vectors & cross-encoder reranking
pip install chromadb sentence-transformers

uvicorn app.main:app --reload --port 8000
```

### 3. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. (If port `8000` is busy, run uvicorn on another port and set `VITE_API_TARGET=http://127.0.0.1:<port>`.)

### 4. Tests & Build
```bash
# Backend
cd backend && pytest

# Frontend
cd frontend && npm run build
```

### 5. Run Real Chunk-Size Experiments
```bash
cd backend
python scripts/run_experiments.py \
  --pdf-dir /path/to/course-pdfs \
  --eval-csv /path/to/eval.csv \
  --out ../results \
  --chunk-sizes 250,500,1000 \
  --retrievers bm25,dense,hybrid_rrf,hybrid_rerank
```
Generates `experiment_summary.csv`, `experiment_details.json`, `recall_at_5.png`, and `mrr.png` from actual runs.

### 6. Docker Deployment
```bash
docker compose up --build
# Optional local Ollama container:
docker compose --profile local-llm up --build
```
The backend container runs as a non-root user with a `/api/health` healthcheck, and Nginx serves gzipped assets with immutable caching and `proxy_buffering off` for SSE streaming. Persistent data is stored in the `studyrag_data` volume (`/data`).

---

## Measured Verification (Local Run)

- **Backend `pytest`**: `30 passed, 1 warning` (Python 3.13.15).
- **Frontend `tsc -b && vite build`**: `0 errors, 0 warnings` — initial JS `188.64 kB` (`58.18 kB` gzip), CSS `23.39 kB` (`5.40 kB` gzip), lazy-loaded `EvaluationPage` `407.62 kB` (`112.37 kB` gzip).
- **Retrieval Benchmark (`Recall@5`, `MRR`)**: *Intentionally empty until run on a real course PDF corpus and evaluation CSV.*

---

## Known Limitations

- `chromadb` and `sentence-transformers` are optional installs in `backend/requirements.txt` to avoid forcing a large PyTorch download for quick starts. BM25 works immediately out of the box; tests exercise all four retriever interfaces with deterministic vector/reranker doubles.
- Scanned/image-only PDFs are detected and rejected cleanly; OCR is planned for a future version.
- Rate limiting is in-memory (single-worker); replace with Redis for multi-replica production deployments.
- When no HuggingFace tokenizer is loaded locally, `token_limits.py` uses a conservative `~1.3 × words` estimate (`is_exact_token_count=False`).
- Dockerfiles and GitHub Actions CI are provided; Docker build was not executed on the development host because Docker is not installed there.

---

## License

MIT License — see [LICENSE](LICENSE).
