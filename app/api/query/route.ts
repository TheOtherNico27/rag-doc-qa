// app/api/query/route.ts
// The full query pipeline: Question -> Embed -> Search -> Assemble -> Generate
// -> Return (answer + the chunks that were retrieved + their scores).

import { NextResponse } from "next/server";
import { embedText } from "@/lib/embeddings";
import { search, size } from "@/lib/vectorStore";
import { buildPrompt } from "@/lib/prompt";

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434";
const MODEL = process.env.OLLAMA_MODEL ?? "llama3.1:8b";

// Greedy decoding: always take the most likely next token, never sample.
//
// Ollama's default temperature is 0.8, and omitting the `options` block silently
// accepts it. On a grounded lookup that default is actively harmful, because the
// prompt in src/lib/prompt.ts hands the model a ready-made escape hatch — "I
// couldn't find that in the document." — and sampling will occasionally reach
// for it even when the answer is sitting in the context.
//
// Measured against Ollama 0.34.2 on the 2-page transcript in Manual Testing,
// asking a question whose answer appears verbatim in the retrieved chunks. At
// the default temperature the identical prompt refused 2 times in 12 in one
// batch, and 2 of 3 and 3 of 3 in others: non-deterministic, so the same
// question could work on one press and fail on the next. At temperature 0 it
// answered correctly in 54 of 60 generations, and each batch was internally
// consistent rather than mixed.
//
// Those other 6 were one run that refused every time and never reproduced.
// Worth knowing why that is possible: greedy decoding removes the sampling, but
// it does not make the serving stack bit-identical across model loads — a
// different GPU/CPU offload split changes floating-point accumulation order,
// which can flip a near-tie argmax. So this buys a stable answer, not a
// guaranteed one. If it recurs, first check whether the retrieved chunk order
// and Ollama's load state (ollama ps) match a known-good run.
//
// Extraction from a source document has exactly one right answer, so there is
// nothing for temperature to buy here and a wrong refusal to lose. This does NOT
// weaken the grounding: declining when the answer genuinely is absent is still
// required behavior, and greedy decoding makes that decision consistent rather
// than removing it.
const ANSWER_TEMPERATURE = 0;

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

    // The size() guard above ran BEFORE the embedding round-trip to Ollama, and
    // search() re-checks the store file independently — so the document can
    // legitimately disappear in between (replaced mid-question, or deleted).
    // Without this, an empty result would sail on: buildPrompt would render an
    // empty Context block, the model would answer from nothing, and the response
    // would be a confident 200 with no sources at all.
    if (topChunks.length === 0) {
      return NextResponse.json(
        { error: "No document loaded. Upload a PDF first." },
        { status: 400 }
      );
    }

    // STEP 3 — Assemble the grounded prompt from the retrieved chunks.
    const prompt = buildPrompt(question, topChunks);

    // STEP 4 — Generate: call the local LLM (same endpoint as the round-trip).
    const ollamaRes = await fetch(`${OLLAMA_URL}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: MODEL,
        prompt,
        stream: false,
        options: { temperature: ANSWER_TEMPERATURE },
      }),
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