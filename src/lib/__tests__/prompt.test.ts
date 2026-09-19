// src/lib/__tests__/prompt.test.ts
// buildPrompt is pure string construction, so the thing that actually broke in
// production is fully testable here: the instruction used to carry a worked
// example, "cite its page number like (page 3)", and the model copied that
// number into an answer about a two-page document.
//
// These tests cannot prove what the model will SAY — only a live run can do that
// — but they can prove the prompt never hands it a page number that does not
// belong to the document, which is what made the bad citation possible.

import { describe, it, expect } from "vitest";
import { buildPrompt } from "@/lib/prompt";
import type { SearchResult } from "@/lib/vectorStore";

// Deliberately free of the string "page", so a page number appearing in the
// built prompt can only have come from the template or a header — never from
// chunk text. The real transcript reads "Page 2 of 2", which would have made the
// central assertion below pass for entirely the wrong reason.
function source(page: number, text = "some retrieved passage"): SearchResult {
  return {
    text,
    page,
    chunkIndex: page - 1,
    embedding: [1, 0, 0],
    score: 0.5,
  };
}

// Every page number the prompt mentions, in any form: "page 3", "(page 3)",
// "[Source 1 — page 3]".
function pagesMentionedIn(prompt: string): number[] {
  return [...prompt.matchAll(/page\s+(\d+)/gi)].map((m) => Number(m[1]));
}

describe("buildPrompt", () => {
  it("mentions no page number that is not one of the retrieved chunks", () => {
    // THE regression test. With the old "like (page 3)" example this fails
    // immediately for a two-page document — which is exactly what shipped.
    const chunks = [source(2), source(1)];

    const mentioned = pagesMentionedIn(buildPrompt("What is CSCI 102?", chunks));

    expect(mentioned.length).toBeGreaterThan(0); // the headers do cite pages
    for (const page of mentioned) {
      expect([1, 2]).toContain(page);
    }
  });

  it("mentions only page 1 for a single-page document", () => {
    // The narrowest version of the same property, and the one the original bug
    // would most obviously violate.
    const mentioned = pagesMentionedIn(buildPrompt("anything?", [source(1)]));

    expect(new Set(mentioned)).toEqual(new Set([1]));
  });

  it("holds for a document with many pages", () => {
    const chunks = [source(7), source(23), source(104)];

    const mentioned = pagesMentionedIn(buildPrompt("anything?", chunks));

    for (const page of mentioned) {
      expect([7, 23, 104]).toContain(page);
    }
  });

  it("includes every retrieved chunk's page", () => {
    const prompt = buildPrompt("anything?", [source(4), source(9)]);

    expect(prompt).toContain("page 4");
    expect(prompt).toContain("page 9");
  });

  it("keeps the [Source N — page X] header format", () => {
    // The instruction now tells the model to read page numbers off these
    // headers, so the format is load-bearing rather than decorative.
    const prompt = buildPrompt("anything?", [source(2), source(5)]);

    expect(prompt).toContain("[Source 1 — page 2]");
    expect(prompt).toContain("[Source 2 — page 5]");
  });

  it("passes the question and the chunk text through intact", () => {
    const prompt = buildPrompt("What is the full name of CSCI 102?", [
      source(1, "CSCI 102 - Fundamentals of Computation"),
    ]);

    expect(prompt).toContain("What is the full name of CSCI 102?");
    expect(prompt).toContain("CSCI 102 - Fundamentals of Computation");
  });

  it("keeps the grounding and decline instructions", () => {
    // These measured 12/12 correct and 6/6 declining at temperature 0. The
    // citation fix must not have quietly loosened them.
    const prompt = buildPrompt("anything?", [source(1)]);

    expect(prompt).toContain("ONLY on the context");
    expect(prompt).toContain(`"I couldn't find that in the document."`);
    expect(prompt).toContain("Do not use outside knowledge");
  });

  it("never claims the source headers are above the instructions", () => {
    // The Context block is assembled AFTER the instruction text, so the headers
    // are always below it. The instruction used to say "in that source's header
    // above", which both contradicted the opening "the context provided below"
    // and pointed the model away from the headers it was told to read.
    //
    // No legitimate wording needs the word "above" at all now, so the assertion
    // is the blunt one: the instruction block must not contain it. A narrower
    // "header ... above" pattern would miss the equally plausible regression
    // "the page number shown above in that source's header".
    const prompt = buildPrompt("anything?", [source(1)]);
    const contextIndex = prompt.indexOf("Context:");

    // Guard the slice. Without this, renaming the marker makes indexOf return
    // -1, "instructions" silently becomes the whole prompt minus one character,
    // and both assertions below start passing for entirely the wrong reason.
    expect(contextIndex).toBeGreaterThan(0);
    const instructions = prompt.slice(0, contextIndex);

    expect(instructions).toContain("provided below");
    expect(instructions).not.toMatch(/\babove\b/i);
  });

  it("still asks for inline citations", () => {
    // The fix was to stop the model copying a literal page number, not to drop
    // prose citations altogether.
    const prompt = buildPrompt("anything?", [source(1)]);

    expect(prompt.toLowerCase()).toContain("cite");
  });
});
