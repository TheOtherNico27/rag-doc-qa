// src/lib/vectorStore.ts
// From-scratch vector store with cosine search + file persistence.
// Persistence is intentionally simple (a JSON file): fine at single-document
// scale, but a production system would use a real vector DB — the JSON file
// would become slow to read/write as the number of embeddings grows.

import { Chunk } from "./chunking";
import { EMBED_MODEL } from "./embeddings";
import { readFileSync, writeFileSync, statSync, unlinkSync } from "fs";
import { join } from "path";

export interface StoredChunk extends Chunk {
  embedding: number[];
}
export interface SearchResult extends StoredChunk {
  score: number;
}

// The file format is versioned so a future change can recognise — and migrate —
// what it is looking at instead of guessing. Version 1 is the first format that
// records anything about itself; see loadFromDisk for the unversioned shape that
// came before it.
const STORE_FORMAT_VERSION = 1;

// What actually gets written to disk.
//
// The vectors alone are not enough. An embedding is only meaningful relative to
// the model that produced it, and nothing about a bare array of numbers says
// which model that was or how wide it is supposed to be. Recording both is what
// lets search() refuse a query it cannot honestly answer, instead of returning a
// confident number computed from two incompatible vector spaces.
interface PersistedStore {
  version: number;
  model: string | null; // null only for a store written before we recorded it
  // Null only for an empty store. measureChunks() enforces that: a non-empty
  // store whose width cannot be established consistently is rejected as corrupt
  // rather than loaded with a null dimension, because a null dimension switches
  // the width check in search() off entirely.
  dimension: number | null;
  chunks: StoredChunk[];
}

// Where the store is persisted. process.cwd() = project root.
const STORE_PATH = join(process.cwd(), "vector-store.json");

// In-memory store, initialized from disk on first load (see loadFromDisk below).
let store: StoredChunk[] = [];
// What produced the vectors currently in `store`. storeModel is null for a
// legacy file that predates this metadata — unknowable, not merely unset.
let storeModel: string | null = null;
let storeDimension: number | null = null;
// Fingerprint of the file the values above were read from, so we can tell
// whether the copy on disk has moved on without us. See ensureFresh().
let loadedStamp: string | null = null;

// --- Persistence helpers ---

// A cheap fingerprint of the store file: modification time plus size.
// Returns null ONLY when the file genuinely does not exist.
//
// Size is compared as well as mtime because mtime alone is only as fine-grained
// as the filesystem's clock — two writes inside the same millisecond would look
// identical. One upload at a time makes that theoretical, but it costs one extra
// field to not depend on the assumption.
//
// Deliberately NOT existsSync-then-statSync. existsSync returns false for ANY
// error, not just a missing file — a momentary lock from a virus scanner or a
// Windows file-in-use race right after a write looks exactly like deletion. That
// distinction matters enormously here, because "the file is gone" makes the
// caller CLEAR the store: a transient blip would silently throw away a perfectly
// good document and leave the user with "No document loaded". So only ENOENT is
// treated as absence; everything else is thrown and handled as the transient
// failure it is.
function currentStamp(): string | null {
  try {
    const stats = statSync(STORE_PATH);
    return `${stats.mtimeMs}:${stats.size}`;
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw err;
  }
}

// Measure the width of a set of chunks, checking every one of them, and throw if
// they do not agree. Returns null only for a genuinely empty set.
//
// Checking EVERY chunk rather than sampling the first is the whole point. The
// dimension this returns is what search() later compares an incoming query
// against, so it has to describe the entire store, not one member of it:
//
//  - if chunks had mixed widths, a query matching the first one would sail past
//    the guard and then score NaN against the others — dotProduct loops to the
//    query's length and reads undefined off the end of the shorter vector. NaN
//    is serialized as null by JSON.stringify, so the user would see a citation
//    with a blank score and no error anywhere.
//  - if the first chunk alone were malformed, sampling it would yield null, and
//    a null dimension DISABLES the width check for every chunk in the store —
//    one bad entry silently switching off the guarantee for all the good ones.
//
// A store that cannot describe itself consistently is corrupt, so this throws
// and lets the caller's existing corrupt-file recovery handle it uniformly.
function measureChunks(chunks: StoredChunk[]): number | null {
  if (chunks.length === 0) return null;

  let dimension: number | null = null;

  for (let i = 0; i < chunks.length; i++) {
    const embedding = chunks[i]?.embedding;

    if (!Array.isArray(embedding) || embedding.length === 0) {
      throw new Error(
        `chunk ${i} has no usable embedding (expected a non-empty array of ` +
          `numbers, got ${embedding === undefined ? "nothing" : typeof embedding})`
      );
    }

    if (dimension === null) {
      dimension = embedding.length;
    } else if (embedding.length !== dimension) {
      throw new Error(
        `chunk ${i} is ${embedding.length}-dimension but earlier chunks are ` +
          `${dimension}-dimension; a store whose vectors disagree on width cannot ` +
          `be searched without producing NaN scores`
      );
    }

    if (!embedding.every((n) => Number.isFinite(n))) {
      throw new Error(
        `chunk ${i} contains a non-finite value; every score computed against it ` +
          `would be NaN`
      );
    }
  }

  return dimension;
}

// Write a store to disk. THROWS if the write fails.
//
// This used to swallow write errors, on the reasoning that the app still worked
// in memory for the rest of the session. That reasoning died with the discovery
// documented on ensureFresh(): each route handler gets its own bundled copy of
// this module, so "in memory" means in ONE route's memory. A document that did
// not reach the file is invisible to the route that answers questions, which
// would go on citing the previous document while the upload reported success.
// Silently degrading to memory-only is therefore not a lesser failure here, it
// is the exact bug this file now exists to prevent. Better to fail the upload.
function writeToDisk(persisted: PersistedStore): void {
  writeFileSync(STORE_PATH, JSON.stringify(persisted));
}

// Load the store from disk if a file exists. Called once when the module loads.
//
// Two shapes are accepted. The current one is the PersistedStore object above.
// The older one is a bare JSON array of chunks, written before the store
// recorded anything about itself — reading it is what stops an upgrade from
// silently discarding a document somebody already ingested. A legacy file is
// migrated in memory (its width is recovered from the vectors; its model stays
// null, because that was never written down and cannot be guessed) and gets
// rewritten in the current format by the next upload.
// Load the store for a given fingerprint. The caller supplies the stamp it
// already measured, rather than this measuring it again: two stats a few
// microseconds apart can disagree, and pairing content with a stamp it did not
// come from is exactly how a needed reload gets skipped.
function loadFromDisk(stamp: string | null): void {
  if (stamp === null) {
    // No file at all — including the case where one was deleted out from under
    // a store we had already loaded, so this has to clear, not return. Only a
    // real ENOENT reaches here; see currentStamp().
    store = [];
    storeModel = null;
    storeDimension = null;
    loadedStamp = null;
    return;
  }

  let raw: string;
  try {
    raw = readFileSync(STORE_PATH, "utf-8");
  } catch (err) {
    // Failing to READ bytes is a different animal from those bytes being bad.
    // The file may be briefly locked while its contents are perfectly valid, so
    // this deliberately leaves both the store and loadedStamp alone: keep
    // serving what we have, and retry on the next read. Stamping here would pin
    // an unreadable-for-one-instant file as permanently broken, and since its
    // bytes never change, the stamp would never change either — the store would
    // stay empty forever over a momentary blip.
    console.error("Could not read the vector store file; keeping what is loaded:", err);
    return;
  }

  try {
    const parsed: unknown = JSON.parse(raw);

    let loadedChunks: StoredChunk[];
    let loadedModel: string | null;
    let recordedDimension: number | null = null;

    if (Array.isArray(parsed)) {
      loadedChunks = parsed as StoredChunk[];
      loadedModel = null; // genuinely unknown — the old format had nowhere to put it
    } else {
      const data = (parsed ?? {}) as Partial<PersistedStore>;
      loadedChunks = Array.isArray(data.chunks) ? (data.chunks as StoredChunk[]) : [];
      loadedModel = typeof data.model === "string" ? data.model : null;
      recordedDimension = typeof data.dimension === "number" ? data.dimension : null;
    }

    // Nothing on disk is trusted on its word. The file could be hand-edited, half
    // written, or left behind by an older build, and every one of those produces
    // valid JSON. Throwing here routes a bad file into the same start-clean
    // recovery as unparseable JSON below, because that is what it is.
    const actualDimension = measureChunks(loadedChunks);

    // The recorded dimension is a claim the file makes about itself; the vectors
    // are the fact. If they disagree, the file has been altered by something that
    // did not maintain its own metadata, so neither number can be trusted.
    if (
      recordedDimension !== null &&
      actualDimension !== null &&
      recordedDimension !== actualDimension
    ) {
      throw new Error(
        `the file records dimension ${recordedDimension} but its vectors are ` +
          `${actualDimension}-dimension`
      );
    }

    // Assign only once everything has been validated — same discipline as
    // replaceStore, so a bad file can never leave the store half-loaded.
    store = loadedChunks;
    storeModel = loadedModel;
    storeDimension = actualDimension;
    loadedStamp = stamp;
  } catch (err) {
    console.error("Could not load vector store from disk:", err);
    // Start clean if the CONTENT is bad, and forget the metadata with it —
    // keeping a stale dimension around would describe vectors we no longer hold.
    store = [];
    storeModel = null;
    storeDimension = null;
    // Stamp it: malformed content will not repair itself, so re-parsing and
    // re-logging the same bytes on every query would be noise, not diligence.
    // A later write changes the stamp, and we try again then. Note this only
    // applies to content we successfully read — an I/O failure returns above
    // without stamping, precisely so that one DOES get retried.
    loadedStamp = stamp;
  }
}

// Re-read the store if the file on disk has changed since we last read it.
//
// THIS IS NOT AN OPTIMISATION — it is what makes the app correct at all, and the
// reason is worth writing down because it is invisible from the source.
//
// Next.js compiles each route handler into its own server bundle, and each
// bundle gets its OWN copy of this module. Verified in .next/dev/server:
// /api/query loads one chunk and /api/upload loads a different one, and both
// contain a full copy of this file. That means two independent sets of `store`,
// `storeModel` and `storeDimension`, and the module-load call to loadFromDisk()
// below runs once per copy.
//
// So an upload mutates the UPLOAD route's copy and writes the file, while the
// QUERY route keeps answering from whatever its own copy happened to read when
// it was first instantiated. The symptom is brutal and silent: upload a new PDF,
// ask a question, and get confidently cited passages from the previous document
// — with real similarity scores, because the arithmetic is fine. It is only
// intermittent because editing any file makes Turbopack recompile the query
// chunk, which re-runs loadFromDisk() and makes it look fixed for a while.
//
// The file on disk is therefore not merely persistence: it is the only channel
// through which the two bundles can agree on what document is loaded. Treating
// it as the source of truth on every read is what makes them agree. A
// globalThis singleton would also paper over this, but only while Next runs a
// single process; re-reading is correct either way.
//
// The stat is microseconds and the parse only happens when the file actually
// changed, so the steady-state cost of being correct here is close to nothing.
// A stat failure here is deliberately allowed to propagate rather than be
// swallowed. If we cannot tell whether the document changed, we cannot honestly
// claim the passages we are about to return came from the current one — and
// confident, wrongly-sourced citations are the exact failure this mechanism
// exists to prevent. Both routes already wrap their work in try/catch, so it
// surfaces as a visible error with a real message rather than a quiet answer
// about the wrong document.
function ensureFresh(): void {
  const stamp = currentStamp();
  if (stamp !== loadedStamp) loadFromDisk(stamp);
}

// Load once when this module is first imported. Guarded, because a throw during
// module evaluation would take down the entire route bundle — a far worse
// outcome than starting empty and picking the file up on the first read.
try {
  ensureFresh();
} catch (err) {
  console.error("Could not load the vector store at startup:", err);
}

// --- Store operations ---

// Swap the entire contents of the store for a new document, atomically.
//
// This deliberately replaces an earlier clear()-then-addChunks() pair. Those
// were two separate steps that each wrote to disk, which meant a failure between
// them left the store EMPTY — not "the old document, intact" and not "the new
// document, ingested", but the one outcome nobody asked for, with the previous
// document already gone from disk and nothing reporting that it had been.
//
// So everything that can fail happens before anything changes: validate, build
// the complete replacement, and only then assign. After the first assignment
// below there is no remaining operation that can throw, so the store is never
// observable in a half-updated state.
//
// It also replaces those two functions rather than joining them. An append-style
// addChunks() is no longer safe now that the store records a model and a width:
// appending vectors from a different model would quietly produce a store whose
// own metadata describes only part of its contents.
export function replaceStore(chunks: Chunk[], embeddings: number[][]): void {
  if (chunks.length !== embeddings.length) {
    throw new Error(
      `Mismatch: ${chunks.length} chunks but ${embeddings.length} embeddings.`
    );
  }

  const next: StoredChunk[] = chunks.map((chunk, i) => ({
    ...chunk,
    embedding: embeddings[i],
  }));

  // embedTexts already guarantees one consistent width per document, but this is
  // an exported function and that invariant lives in another module. Re-checking
  // here means the store's recorded dimension is always true of everything in it,
  // whoever called this — and it throws before anything below is touched.
  const dimension = measureChunks(next);

  // Write BEFORE touching memory, and let a write failure throw.
  //
  // The ordering is what makes this atomic in the way that actually matters.
  // Since each route bundle has its own copy of this module, the file is the
  // only thing the QUERY route can see — so a document that did not reach disk
  // is not ingested, whatever this copy's memory says. Updating memory first and
  // shrugging off a failed write would hand the caller a success while the route
  // that answers questions carried on citing the previous document. Writing
  // first means a failure leaves the previous document intact everywhere and the
  // upload reports the error instead of pretending.
  writeToDisk({
    version: STORE_FORMAT_VERSION,
    model: EMBED_MODEL,
    dimension,
    chunks: next,
  });

  // Past this line nothing throws.
  store = next;
  storeModel = EMBED_MODEL;
  storeDimension = dimension;

  // Record what we just wrote, so this copy does not turn around and re-read its
  // own work. If the stamp cannot be read, fall back to null: a needless re-read
  // next time is harmless, trusting a guess is not.
  try {
    loadedStamp = currentStamp();
  } catch {
    loadedStamp = null;
  }
}

// Throw away the persisted document entirely, file and all.
//
// Called once per server start (see instrumentation.ts at the project root).
// The app is a single-document Q&A tool: the browser already shows "Choose File"
// on a fresh load, but the store used to survive a restart, so the server would
// quietly still be holding the previous document and would happily answer
// questions about a PDF the user never uploaded in this session. This makes the
// server agree with what the page is telling them.
//
// Deleting rather than writing an empty store is deliberate: it makes "no
// document" and "no file" the same state, so a restart is indistinguishable from
// a first-ever run, and every reader already handles a missing file
// (currentStamp returns null, loadFromDisk clears). A missing file is therefore
// the normal case here, not an error — ENOENT is success.
export function clearStoredDocument(): void {
  try {
    unlinkSync(STORE_PATH);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT") {
      // Deliberately not fatal. The worst outcome is that a document survives
      // the restart, which is exactly the behaviour we had before this existed —
      // not worth refusing to start the server over.
      console.error("Could not clear the stored document:", err);
    }
  }

  store = [];
  storeModel = null;
  storeDimension = null;
  loadedStamp = null;
}

export function size(): number {
  ensureFresh();
  return store.length;
}

// --- The math (unchanged) ---

function dotProduct(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function magnitude(v: number[]): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

// Exported ONLY so the unit tests can exercise the math directly. The store
// itself is deliberately module-level state backed by a real file, so the
// searchable surface is hard to test without touching disk -- this one pure
// function is the part worth pinning down, and exporting it costs nothing.
export function cosineSimilarity(a: number[], b: number[]): number {
  const magA = magnitude(a);
  const magB = magnitude(b);
  if (magA === 0 || magB === 0) return 0;
  return dotProduct(a, b) / (magA * magB);
}

// --- Search ---

// Refuse to score a query against vectors it is not comparable with.
//
// Why this has to exist: dotProduct loops to `a.length`. Hand it a query vector
// of a different width than the stored ones and nothing errors — if the query is
// shorter it computes a PARTIAL dot product and divides it by the full magnitude
// of the stored vector, producing a plausible-looking number that is simply
// wrong; if it is longer, b[i] is undefined, a[i] * undefined is NaN, and
// JSON.stringify renders that as null in the API response. Either way the user
// gets citations with no warning that the scores behind them are meaningless,
// which is precisely the guarantee this project exists to make.
//
// The realistic way to get there: change OLLAMA_EMBEDDING_MODEL, restart, and
// query an already-ingested document without re-uploading it.
//
// Width is checked, and so is the model NAME, because width alone is not enough:
// two different models can both emit 768-dimension vectors while placing them in
// completely unrelated spaces. A width check cannot tell those apart; the name
// can. When the model is unknown (a legacy store) only width can be checked, and
// the error says so rather than implying a guarantee it cannot make.
function assertQueryIsComparable(queryEmbedding: number[]): void {
  if (store.length === 0) return; // nothing to be incomparable with

  if (storeModel !== null && storeModel !== EMBED_MODEL) {
    throw new Error(
      `The stored document was embedded with "${storeModel}", but ` +
        `OLLAMA_EMBEDDING_MODEL is now "${EMBED_MODEL}". Vectors from different ` +
        `models are not comparable even at the same width, so any similarity ` +
        `score between them would be meaningless. Re-upload the document to ` +
        `rebuild the store with "${EMBED_MODEL}".`
    );
  }

  if (storeDimension !== null && queryEmbedding.length !== storeDimension) {
    const provenance =
      storeModel === null
        ? "which model produced the stored document was never recorded"
        : `the stored document was embedded with "${storeModel}"`;
    throw new Error(
      `Stored vectors are ${storeDimension}-dimension but "${EMBED_MODEL}" just ` +
        `produced a ${queryEmbedding.length}-dimension query vector — ` +
        `${provenance}. Comparing different widths does not error on its own: it ` +
        `silently yields partial or NaN scores. Re-upload the document to rebuild ` +
        `the store with the current model.`
    );
  }
}

export function search(queryEmbedding: number[], k: number = 4): SearchResult[] {
  // Before anything else: make sure we are searching the document that is
  // actually loaded, not one a different route bundle replaced minutes ago.
  ensureFresh();
  assertQueryIsComparable(queryEmbedding);

  const scored: SearchResult[] = store.map((item) => ({
    ...item,
    score: cosineSimilarity(queryEmbedding, item.embedding),
  }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, k);
}
