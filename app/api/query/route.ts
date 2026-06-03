// app/api/query/route.ts
// The full query pipeline: Question -> Embed -> Search -> Assemble -> Generate
// -> Return (answer + the chunks that were retrieved + their scores).

import { NextResponse } from "next/server";
import { embedText } from "@/lib/embeddings";
import { search, size } from "@/lib/vectorStore";
import { buildPrompt } from "@/lib/prompt";

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434";
const MODEL = process.env.OLLAMA_MODEL ?? "llama3.1:8b";

export async function POST(request: Request) {
  try {
    const { question } = await request.json();

    if (!question || typeof question !== "string") {
      return NextResponse.json(
        { error: "No question provided." },
        { status: 400 }
      );
    }

    // Guard: is there a document loaded? (Store is empty until something's uploaded.)
    if (size() === 0) {
      return NextResponse.json(
        { error: "No document loaded. Upload a PDF first." },
        { status: 400 }
      );
    }

    // STEP 1 — Embed the question (same model as the chunks => same vector space).
    const queryVector = await embedText(question);

    // STEP 2 — Search: find the top-k most similar chunks. THIS calls your
    // from-scratch cosine search.
    const topChunks = search(queryVector, 4);

    // STEP 3 — Assemble the grounded prompt from the retrieved chunks.
    const prompt = buildPrompt(question, topChunks);

    // STEP 4 — Generate: call the local LLM (same endpoint as the round-trip).
    const ollamaRes = await fetch(`${OLLAMA_URL}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: MODEL, prompt, stream: false }),
    });

    if (!ollamaRes.ok) {
      const errText = await ollamaRes.text();
      return NextResponse.json(
        { error: `Ollama error (${ollamaRes.status}): ${errText}` },
        { status: 500 }
      );
    }

    const data = await ollamaRes.json();

    // STEP 5 — Return the answer AND the retrieved chunks with their scores.
    // The citations come from RETRIEVAL (provable), shown alongside the answer.
    return NextResponse.json({
      answer: data.response,
      sources: topChunks.map((c) => ({
        page: c.page,
        score: c.score,
        preview: c.text.slice(0, 200),
      })),
    });
  } catch (err) {
    return NextResponse.json(
      { error: `Query failed: ${err instanceof Error ? err.message : String(err)}` },
      { status: 500 }
    );
  }
}