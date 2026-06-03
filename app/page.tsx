// app/page.tsx
"use client";

import { useState } from "react";

interface Source {
  page: number;
  score: number;
  preview: string;
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [uploadInfo, setUploadInfo] = useState<string>("");
  const [docLoaded, setDocLoaded] = useState(false); // gates the question box
  const [uploading, setUploading] = useState(false);

  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState<Source[]>([]);
  const [asking, setAsking] = useState(false);

  const [error, setError] = useState("");

  async function handleUpload() {
    if (!file) return;
    setUploading(true);
    setError("");
    setUploadInfo("");
    setAnswer("");
    setSources([]);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (data.error) setError(data.error);
      else {
        setUploadInfo(
          `${data.fileName} · ${data.totalPages} pages · ${data.storedChunks} chunks`
        );
        setDocLoaded(true); // unlock the question box
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk() {
    if (!question.trim()) return;
    setAsking(true);
    setError("");
    setAnswer("");
    setSources([]);
    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const data = await res.json();
      if (data.error) setError(data.error);
      else {
        setAnswer(data.answer);
        setSources(data.sources ?? []);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setAsking(false);
    }
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-2xl flex-col gap-10 px-6 py-20">
      {/* Header */}
      <header>
        <h1 className="text-3xl font-semibold tracking-tight">
          RAG Document Q&A
        </h1>
        <p className="mt-2 text-sm text-[var(--muted)]">
          Upload a PDF and ask questions. Answered locally, grounded in the
          document, with cited sources.
        </p>
      </header>

      {/* Upload */}
      <section className="rounded-md border bg-[var(--card)] p-6">
        <div className="mb-4 flex items-center gap-2">
          <span className="mono flex h-5 w-5 items-center justify-center rounded-full border text-[11px] text-[var(--muted)]">
            1
          </span>
          <h2 className="text-sm font-medium">Upload a document</h2>
        </div>
        <div className="flex items-center gap-3">
          <input
            type="file"
            accept="application/pdf"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="block w-full text-sm text-[var(--muted)] file:mr-3 file:rounded file:border file:border-[var(--border)] file:bg-transparent file:px-3 file:py-1.5 file:text-sm file:text-[var(--foreground)] hover:file:bg-white/5"
          />
          <button
            onClick={handleUpload}
            disabled={!file || uploading}
            className="shrink-0 rounded bg-[var(--accent)] px-4 py-2 text-sm font-medium text-black transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-30"
          >
            {uploading ? "Ingesting…" : "Ingest"}
          </button>
        </div>
        {uploadInfo && (
          <p className="mono mt-3 text-xs text-[var(--muted)]">✓ {uploadInfo}</p>
        )}
      </section>

      {/* Ask — gated until a doc is loaded */}
      <section
        className={`rounded-md border bg-[var(--card)] p-6 transition-opacity ${
          docLoaded ? "opacity-100" : "opacity-40"
        }`}
      >
        <div className="mb-4 flex items-center gap-2">
          <span className="mono flex h-5 w-5 items-center justify-center rounded-full border text-[11px] text-[var(--muted)]">
            2
          </span>
          <h2 className="text-sm font-medium">Ask a question</h2>
        </div>
        <div className="flex items-center gap-3">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && docLoaded && handleAsk()}
            disabled={!docLoaded}
            placeholder={
              docLoaded ? "What is this document about?" : "Upload a document first"
            }
            className="w-full rounded border bg-transparent px-3 py-2 text-sm placeholder:text-[var(--muted)] focus:border-white/20 focus:outline-none disabled:cursor-not-allowed"
          />
          <button
            onClick={handleAsk}
            disabled={!docLoaded || !question.trim() || asking}
            className="shrink-0 rounded bg-[var(--accent)] px-4 py-2 text-sm font-medium text-black transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-30"
          >
            {asking ? "Thinking…" : "Ask"}
          </button>
        </div>
      </section>

      {/* Answer */}
      {answer && (
        <section className="rounded-md border bg-[var(--card)] p-6">
          <h2 className="mb-3 text-xs font-medium uppercase tracking-wider text-[var(--muted)]">
            Answer
          </h2>
          <p className="whitespace-pre-wrap text-sm leading-relaxed">{answer}</p>
        </section>
      )}

      {/* Sources — the differentiator */}
      {sources.length > 0 && (
        <section className="rounded-md border bg-[var(--card)] p-6">
          <h2 className="mb-1 text-xs font-medium uppercase tracking-wider text-[var(--muted)]">
            Retrieved sources
          </h2>
          <p className="mb-4 text-xs text-[var(--muted)]">
            The passages this answer is grounded in, ranked by similarity.
          </p>
          <div className="flex flex-col gap-3">
            {sources.map((s, i) => (
              <div key={i} className="rounded border p-3">
                <div className="mono mb-1.5 flex items-center gap-3 text-[11px] text-[var(--muted)]">
                  <span>source {i + 1}</span>
                  <span>·</span>
                  <span>page {s.page}</span>
                  <span>·</span>
                  <span>similarity {s.score.toFixed(3)}</span>
                </div>
                <p className="text-xs leading-relaxed text-[var(--foreground)]/80">
                  {s.preview}…
                </p>
              </div>
            ))}
          </div>
        </section>
      )}

      {error && (
        <div className="rounded-md border border-red-500/20 bg-red-500/5 p-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}
    </main>
  );
}