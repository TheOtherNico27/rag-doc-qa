// src/lib/vectorStore.ts
// From-scratch vector store with cosine search + file persistence.
// Persistence is intentionally simple (a JSON file): fine at single-document
// scale, but a production system would use a real vector DB — the JSON file
// would become slow to read/write as the number of embeddings grows.

import { Chunk } from "./chunking";
import { readFileSync, writeFileSync, existsSync } from "fs";
import { join } from "path";

export interface StoredChunk extends Chunk {
  embedding: number[];
}
export interface SearchResult extends StoredChunk {
  score: number;
}

// Where the store is persisted. process.cwd() = project root.
const STORE_PATH = join(process.cwd(), "vector-store.json");

// In-memory store, initialized from disk on first load (see loadFromDisk below).
let store: StoredChunk[] = [];

// --- Persistence helpers ---

// Save the current store to disk. Called after every change.
function saveToDisk(): void {
  try {
    writeFileSync(STORE_PATH, JSON.stringify(store));
  } catch (err) {
    // Non-fatal: if the write fails, the app still works in-memory this session.
    console.error("Could not save vector store to disk:", err);
  }
}

// Load the store from disk if a file exists. Called once when the module loads.
function loadFromDisk(): void {
  try {
    if (existsSync(STORE_PATH)) {
      const raw = readFileSync(STORE_PATH, "utf-8");
      store = JSON.parse(raw) as StoredChunk[];
    }
  } catch (err) {
    console.error("Could not load vector store from disk:", err);
    store = []; // start clean if the file is corrupt
  }
}

// Run the load immediately when this module is first imported.
loadFromDisk();

// --- Store operations ---

export function addChunks(chunks: Chunk[], embeddings: number[][]): void {
  if (chunks.length !== embeddings.length) {
    throw new Error(
      `Mismatch: ${chunks.length} chunks but ${embeddings.length} embeddings.`
    );
  }
  chunks.forEach((chunk, i) => {
    store.push({ ...chunk, embedding: embeddings[i] });
  });
  saveToDisk(); // persist after adding
}

export function clear(): void {
  store = [];
  saveToDisk(); // persist the empty state too
}

export function size(): number {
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

function cosineSimilarity(a: number[], b: number[]): number {
  const magA = magnitude(a);
  const magB = magnitude(b);
  if (magA === 0 || magB === 0) return 0;
  return dotProduct(a, b) / (magA * magB);
}

// --- Search (unchanged) ---

export function search(queryEmbedding: number[], k: number = 4): SearchResult[] {
  const scored: SearchResult[] = store.map((item) => ({
    ...item,
    score: cosineSimilarity(queryEmbedding, item.embedding),
  }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, k);
}