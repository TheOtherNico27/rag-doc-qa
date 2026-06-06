# RAG Document Q&A

A document question-answering app that runs **entirely locally** — no external APIs, no data leaving your machine. Upload a PDF, ask questions about it, and get answers grounded in the document with cited sources and similarity scores.

Built with Next.js (full-stack) and a local LLM via Ollama. The entire RAG pipeline — parsing, chunking, embeddings, vector search, and generation — runs on local infrastructure.

## What it does

1. **Upload** a text-based PDF.
2. The app **parses** it page-by-page, **chunks** the text with overlap, **embeds** each chunk into a vector using a local embedding model, and **stores** the vectors.
3. **Ask a question.** The app embeds your question, finds the most relevant chunks by cosine similarity, and feeds them to a local LLM with instructions to answer *only* from those chunks.
4. You get an **answer with cited page numbers**, plus a panel showing exactly which passages were retrieved and their similarity scores — so you can see what the answer is grounded in.

If the answer isn't in the document, the app says so rather than making something up.

## Architecture

The browser never talks to the LLM directly. It calls the app's own API routes, which run server-side and call Ollama's local HTTP API. This keeps retrieval logic and data on the server and avoids browser security (CORS) issues.


```mermaid
flowchart TD
    A[Browser<br/>Next.js page]
    B[Next.js API route<br/>server-side]
    C[Ollama local<br/>embedding model + answer LLM]

    A -->|POST /api/upload<br/>or /api/query| B
    B -->|fetch → http://localhost:11434| C
```

**Pipeline modules** (`src/lib/`):
- `chunking.ts` — splits page text into overlapping chunks, tagged with page numbers.
- `embeddings.ts` — turns text into vectors via Ollama's embedding endpoint.
- `vectorStore.ts` — an in-memory vector store with from-scratch cosine-similarity search, persisted to a JSON file. Built behind a small interface so a real vector database could be swapped in.
- `prompt.ts` — builds the grounded prompt that constrains the LLM to the retrieved context.

## Tech stack

| Layer | Choice |
|---|---|
| Frontend + backend | Next.js (App Router), TypeScript, Tailwind CSS |
| PDF parsing | unpdf (page-level text extraction) |
| Embeddings | nomic-embed-text via Ollama (768-dim, runs on CPU) |
| Vector search | From-scratch cosine similarity (no vector DB) |
| LLM | Llama 3.1 8B via Ollama (configurable) |

## Prerequisites

- **Node.js 20.9+** — check with `node -v`.
- **[Ollama](https://ollama.com/download)** — installed and running.
- The required models pulled (see below).

## Setup

**1. Clone and install dependencies**

```bash
git clone https://github.com/YOUR_USERNAME/rag-doc-qa.git
cd rag-doc-qa
npm install
```

**2. Install Ollama and pull the models**

Download Ollama from [ollama.com/download](https://ollama.com/download), then pull the embedding model and the answer model:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

Ollama runs as a background service on `http://localhost:11434`. Confirm it's running:

```bash
ollama list
```

**3. Create your environment file**

This project reads model config from `.env.local`, which is **not** committed to git (it's machine-specific). Create it in the project root:

```bash
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
OLLAMA_EMBED_MODEL=nomic-embed-text
```

> Running on a lower-memory machine? Use a smaller model — pull it first, then point the config at it. For example:
> ```
> ollama pull llama3.2
> ```
> then set `OLLAMA_MODEL=llama3.2` in `.env.local`. Your application code doesn't change — only which model Ollama loads.


**4. Run it**

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000), upload a PDF, and ask away.

## Configuration

All model settings live in `.env.local` (see above). Chunking parameters (`CHUNK_SIZE`, `CHUNK_OVERLAP`) are constants at the top of `src/lib/chunking.ts` if you want to tune them.

## Limitations and scope

This is a portfolio project scoped to demonstrate the RAG pipeline clearly. Known limitations:

- **Text-based PDFs only.** Scanned/image PDFs would need OCR, which isn't implemented.
- **One document at a time.** Uploading a new document replaces the previous one. No multi-document corpus or per-user isolation.
- **Local-only.** Designed to run on your machine, not deployed. No authentication.
- **Answer quality is bounded by the local model.** An 8B model gives solid, grounded answers but won't match a frontier model's fluency.
- **Persistence is a JSON file.** Fine at single-document scale; a production system would use a dedicated vector database, which would handle large embedding sets far more efficiently.

## What I'd do for a production version

- Swap the from-scratch vector store for a real vector database (the storage layer is already isolated behind an interface to make this a contained change).
- Add OCR for scanned documents.
- Support multiple documents and user sessions.
- Use a proper tokenizer for chunk sizing instead of character-count approximation.
- Add retrieval evaluation to measure and tune answer quality.

## Troubleshooting

- **"Could not reach Ollama"** — Ollama isn't running. Start it / confirm with `ollama list`.
- **"No document loaded"** — upload a PDF before asking.
- **Empty / no text extracted** — the PDF is likely scanned (image-based); try a text-based PDF.
- **(Windows) `npm` scripts blocked** — if PowerShell blocks scripts, run once: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.