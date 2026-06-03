// app/api/chat/route.ts
// This runs on the SERVER. The browser never talks to Ollama directly —
// it talks to this route, and this route talks to Ollama. That indirection
// is the standard backend pattern and avoids browser security blocks (CORS).

import { NextResponse } from "next/server";

// POST handler: the function name "POST" tells Next.js this responds to
// HTTP POST requests at /api/chat. (Folder path = URL.)
export async function POST() {
  // Read config from environment (.env.local). Fall back to sensible defaults
  // so the app still works if a var is missing — but the env var is what lets
  // the SAME code run a big model on the PC and a small one on the laptop.
  const model = process.env.OLLAMA_MODEL ?? "llama3.1:8b";
  const ollamaUrl = process.env.OLLAMA_URL ?? "http://localhost:11434";

  // For this round-trip test, the prompt is hardcoded. In Phase 4 this becomes
  // "retrieved chunks + the user's question." Right now we only prove the pipe.
  const prompt = "In one short sentence, explain what a vector embedding is.";

  try {
    // Call Ollama's generate endpoint. This is the EXACT call the RAG app's
    // "Generate" step will make later — we're building that box in isolation.
    const ollamaResponse = await fetch(`${ollamaUrl}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        prompt,
        stream: false, // false = wait for the full answer, then return it once.
                       // (Streaming token-by-token is a "later" enhancement.)
      }),
    });

    // If Ollama isn't running or the model name is wrong, this catches it
    // with a clear message instead of a cryptic crash.
    if (!ollamaResponse.ok) {
      const errorText = await ollamaResponse.text();
      return NextResponse.json(
        { error: `Ollama error (${ollamaResponse.status}): ${errorText}` },
        { status: 500 }
      );
    }

    // Ollama returns JSON; the generated text is in the "response" field.
    const data = await ollamaResponse.json();

    // Send just the answer back to the browser as JSON.
    return NextResponse.json({ answer: data.response });
  } catch (err) {
    // This fires if the fetch itself fails — usually "Ollama isn't running."
    return NextResponse.json(
      {
        error:
          "Could not reach Ollama. Is it running? Try `ollama list` in a terminal. " +
          `Details: ${err instanceof Error ? err.message : String(err)}`,
      },
      { status: 500 }
    );
  }
}