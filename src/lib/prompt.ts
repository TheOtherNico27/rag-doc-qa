// src/lib/prompt.ts
// Builds the grounded prompt: the heart of RAG's trustworthiness. The
// instructions here are what force the model to answer FROM the retrieved
// context and to decline when the answer isn't present (instead of hallucinating).

import { SearchResult } from "./vectorStore";

export function buildPrompt(question: string, chunks: SearchResult[]): string {
  // Format each retrieved chunk with its page number, so the model has the
  // source location available and CAN cite it.
  const context = chunks
    .map((c, i) => `[Source ${i + 1} — page ${c.page}]\n${c.text}`)
    .join("\n\n---\n\n");

  // The instructions are deliberate:
  //  - "only on the context" = the grounding constraint
  //  - "If the answer is not in the context, say so" = decline, don't hallucinate
  //  - "cite the source/page" = enables inline citations in the answer
  return `You are a helpful assistant answering questions about a document. Answer the question based ONLY on the context provided below.

If the answer is not contained in the context, say "I couldn't find that in the document." Do not use outside knowledge. When you use information from a source, cite its page number like (page 3).

Context:
${context}

Question: ${question}

Answer:`;
}