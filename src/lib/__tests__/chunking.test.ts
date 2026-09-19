// src/lib/__tests__/chunking.test.ts
// Chunking is pure and has no I/O, which makes it the easiest thing in the
// project to pin down — and among the most valuable, because every citation
// the app shows depends on a chunk carrying the right page number.

import { describe, it, expect } from "vitest";
import { chunkDocument, CHUNK_SIZE, CHUNK_OVERLAP } from "@/lib/chunking";

// Deterministic filler containing no whitespace, so the .trim() inside
// chunkPage cannot shift offsets and every slice comparison below lines up
// with exact character positions.
function filler(length: number): string {
  return Array.from({ length }, (_, i) =>
    String.fromCharCode(97 + (i % 26))
  ).join("");
}

describe("chunkDocument", () => {
  it("returns no chunks for a document with no pages", () => {
    expect(chunkDocument([])).toEqual([]);
  });

  it("skips pages that are empty or contain only whitespace", () => {
    // Arrange: a scanned PDF often yields blank pages between real ones.
    const pages = ["", "   \n\t  ", filler(50)];

    // Act
    const chunks = chunkDocument(pages);

    // Assert: only the page with real text produces a chunk, and it keeps its
    // own 1-based page number rather than being renumbered to 1.
    expect(chunks).toHaveLength(1);
    expect(chunks[0].page).toBe(3);
  });

  it("keeps a page shorter than CHUNK_SIZE as a single chunk", () => {
    const chunks = chunkDocument([filler(CHUNK_SIZE - 1)]);

    expect(chunks).toHaveLength(1);
    expect(chunks[0].text).toHaveLength(CHUNK_SIZE - 1);
  });

  it("keeps a page of exactly CHUNK_SIZE as a single chunk", () => {
    // Boundary case: the <= in chunkPage means this must NOT split.
    const chunks = chunkDocument([filler(CHUNK_SIZE)]);

    expect(chunks).toHaveLength(1);
  });

  it("trims surrounding whitespace off a page", () => {
    const chunks = chunkDocument(["\n  hello world  \n"]);

    expect(chunks[0].text).toBe("hello world");
  });

  it("splits a long page into chunks that never exceed CHUNK_SIZE", () => {
    const chunks = chunkDocument([filler(CHUNK_SIZE * 2)]);

    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) {
      expect(chunk.text.length).toBeLessThanOrEqual(CHUNK_SIZE);
    }
  });

  it("overlaps consecutive chunks by exactly CHUNK_OVERLAP characters", () => {
    // This is the property the whole overlap idea exists for: an idea that
    // straddles a boundary has to survive intact in at least one chunk, or it
    // becomes unretrievable. The tail of each chunk must be the head of the next.
    const chunks = chunkDocument([filler(CHUNK_SIZE * 3)]);

    expect(chunks.length).toBeGreaterThan(2);
    for (let i = 0; i < chunks.length - 1; i++) {
      const tail = chunks[i].text.slice(-CHUNK_OVERLAP);
      const head = chunks[i + 1].text.slice(0, CHUNK_OVERLAP);
      expect(head).toBe(tail);
    }
  });

  it("never emits a trailing chunk made only of overlap", () => {
    // Adversarial length: one character past where the loop would otherwise
    // stop, which is exactly the case the early `break` in chunkPage guards.
    // Every emitted chunk must carry at least one character the previous one
    // did not, so it must come out longer than the overlap itself.
    const length = CHUNK_SIZE + (CHUNK_SIZE - CHUNK_OVERLAP) + 1;
    const chunks = chunkDocument([filler(length)]);

    const last = chunks[chunks.length - 1];
    expect(last.text.length).toBeGreaterThan(CHUNK_OVERLAP);
  });

  it("numbers pages from 1 and tags every chunk with its own page", () => {
    const chunks = chunkDocument([filler(50), filler(60), filler(70)]);

    expect(chunks.map((c) => c.page)).toEqual([1, 2, 3]);
  });

  it("numbers chunkIndex sequentially across the whole document", () => {
    // Page 1 splits into several chunks; page 2 does not. chunkIndex is a
    // document-wide counter, so it must not restart on each page.
    const chunks = chunkDocument([filler(CHUNK_SIZE * 2), filler(50)]);

    expect(chunks.map((c) => c.chunkIndex)).toEqual(chunks.map((_, i) => i));
    expect(chunks[chunks.length - 1].page).toBe(2);
  });
});
