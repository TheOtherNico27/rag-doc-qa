// src/lib/embeddings.ts
// Turns text into vectors by calling Ollama's LOCAL embeddings endpoint.
// This is reused in two places: embedding document chunks (ingestion, now)
// and embedding the user's question (retrieval, Phase 4). Using the SAME
// function for both is what guarantees they land in the same vector space.

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434";
// A SEPARATE env var for the embedding model — it's a different model from
// the answer LLM, with a different job. Keeping them separate means you can
// swap either independently.
const EMBED_MODEL = process.env.OLLAMA_EMBEDDING_MODEL ?? "nomic-embed-text";

// Embed ONE piece of text -> one vector (array of 768 numbers for nomic).
export async function embedText(text: string): Promise<number[]> {
  const res = await fetch(`${OLLAMA_URL}/api/embeddings`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: EMBED_MODEL,
      prompt: text, // the text to embed
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(
      `Ollama embeddings error (${res.status}): ${errText}. ` +
        `Is "${EMBED_MODEL}" pulled? Try: ollama pull ${EMBED_MODEL}`
    );
  }

  const data = await res.json();
  // Ollama returns the vector in the "embedding" field.
  return data.embedding as number[];
}

// Embed MANY texts -> many vectors, in order.
// Done sequentially (one at a time). Simple and reliable; for your scale
// (one document, tens-to-hundreds of chunks) this is perfectly fine.
// A production optimization would batch or parallelize these calls.
export async function embedTexts(texts: string[]): Promise<number[][]> {
  const vectors: number[][] = [];
  for (const text of texts) {
    const vec = await embedText(text);
    vectors.push(vec);
  }
  return vectors;
}