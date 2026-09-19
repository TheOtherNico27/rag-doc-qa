// src/lib/chunking.ts
// Pure text-chunking logic — no server/web concerns, so it lives in its own
// module (easy to reason about, easy to swap, easy to test).

// Tuning knobs as named constants: changing chunking behavior is a one-line
// edit here, and the names document intent. Measured in CHARACTERS — a
// pragmatic approximation of tokens (good enough at this scale; a real
// tokenizer would be the production upgrade).
export const CHUNK_SIZE = 1000;     // ~150-200 words: one coherent idea
export const CHUNK_OVERLAP = 150;   // ~15%: protects ideas straddling boundaries

// A chunk knows its text AND where it came from. The page number is what
// makes citations possible downstream.
export interface Chunk {
  text: string;
  page: number;     // 1-based page number this chunk came from
  chunkIndex: number; // position of this chunk in the whole document (for reference)
}

// Split ONE page's text into overlapping chunks. It returns BARE STRINGS: the
// page number is attached by chunkDocument below, which is the only place that
// knows it. This used to take a pageNumber it never read, so the signature
// claimed a responsibility the body did not have. tsc stayed quiet about that —
// this project does not enable noUnusedParameters, and strict does not imply it
// — so the only thing that ever complained was ESLint, and only as a warning.
// Dropping the parameter makes the type say what the function actually does.
function chunkPage(pageText: string): string[] {
  const chunks: string[] = [];
  const cleaned = pageText.trim();

  if (cleaned.length === 0) return chunks; // skip empty pages

  // If the page is smaller than one chunk, it's a single chunk.
  if (cleaned.length <= CHUNK_SIZE) {
    chunks.push(cleaned);
    return chunks;
  }

  // Step forward by (size - overlap) each time, so consecutive chunks
  // share `overlap` characters. The step is what creates the overlap.
  const step = CHUNK_SIZE - CHUNK_OVERLAP;

  for (let start = 0; start < cleaned.length; start += step) {
    const chunk = cleaned.slice(start, start + CHUNK_SIZE);
    chunks.push(chunk);

    // If this chunk reached the end of the text, stop —
    // prevents a tiny trailing chunk made only of overlap.
    if (start + CHUNK_SIZE >= cleaned.length) break;
  }

  return chunks;
}

// Take the per-page text array from unpdf and produce a flat list of Chunks,
// each tagged with its source page. THIS is where page numbers get attached.
export function chunkDocument(pages: string[]): Chunk[] {
  const allChunks: Chunk[] = [];
  let globalIndex = 0;

  pages.forEach((pageText, i) => {
    const pageNumber = i + 1; // unpdf array is 0-based; pages are 1-based
    const pageChunks = chunkPage(pageText);

    pageChunks.forEach((text) => {
      allChunks.push({ text, page: pageNumber, chunkIndex: globalIndex });
      globalIndex++;
    });
  });

  return allChunks;
}