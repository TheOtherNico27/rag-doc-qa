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
  //
  // NOTE THE ABSENCE OF A WORKED EXAMPLE, which is deliberate and was learned
  // the hard way. This instruction used to end "cite its page number like
  // (page 3)", and the model duly answered "C (page 3)" about a TWO-page
  // document. It was not reasoning about the page at all — it copied the number
  // out of the example. Any literal page number here is a number the model can
  // echo, so the instruction now contains no digits and points at the
  // [Source N — page X] headers instead, which are built from the retrieved
  // chunks and are therefore always right for the document in hand.
  // prompt.test.ts enforces this: it fails if the prompt ever mentions a page
  // that is not one of the chunks'.
  //
  // Cosmetic rather than load-bearing — the page numbers the UI shows come from
  // retrieval and are never parsed out of the model's prose — but a wrong number
  // sitting beside a right one undermines trust in both.
  //
  // NOTE ALSO THE ABSENCE OF A DIRECTION WORD for where the headers are. This
  // used to say "in that source's header above", which contradicted the opening
  // sentence's "the context provided below": the Context block is assembled
  // AFTER these instructions, so "above" pointed away from the very headers the
  // model was being told to read.
  //
  // Measured, not assumed: a temperature-0 A/B on the 2-page transcript returned
  // IDENTICAL answers either way across three questions (two correct citations,
  // one correct decline). This is therefore a text-correctness fix, NOT a
  // measured behavior fix — an instruction should not contradict itself whether
  // or not an 8B model happens to trip over it.
  //
  // "That source's header" is unambiguous without a direction, so the word was
  // dropped rather than flipped. One direction word does survive, in the opening
  // sentence, and prompt.test.ts pins it on purpose: reorder this prompt and that
  // assertion fails, forcing a human decision instead of letting the two
  // sentences drift apart again.
  return `You are a helpful assistant answering questions about a document. Answer the question based ONLY on the context provided below.

If the answer is not contained in the context, say "I couldn't find that in the document." Do not use outside knowledge. When you use information from a source, cite it with the page number shown in that source's header, in parentheses. Use only page numbers that appear in those headers — never infer or invent one.

Context:
${context}

Question: ${question}

Answer:`;
}