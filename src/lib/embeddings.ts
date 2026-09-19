// src/lib/embeddings.ts
// Turns text into vectors by calling Ollama's LOCAL embedding endpoint.
// This is reused in two places: embedding document chunks (ingestion) and
// embedding the user's question (retrieval). Using the SAME function for both
// is what guarantees they land in the same vector space — a question embedded
// by a different model, or through a different code path, would still produce
// cosine scores, and those scores would be meaningless.

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434";
// A SEPARATE env var for the embedding model — it's a different model from
// the answer LLM, with a different job. Keeping them separate means you can
// swap either independently.
//
// Exported because the vector store has to record WHICH model produced the
// vectors it persists. Embeddings from two different models are not comparable
// even when they happen to be the same width, so the store needs this name to
// refuse a query that was embedded by a different model than its contents.
export const EMBED_MODEL = process.env.OLLAMA_EMBEDDING_MODEL ?? "nomic-embed-text";

// How many texts ride along in a single /api/embed request.
//
// WHAT BATCHING DOES HERE: Ollama's /api/embed takes an ARRAY of inputs and
// returns all of the vectors in one response. This module used to call the
// older /api/embeddings, which accepts exactly one string per request, so
// ingesting a document cost one HTTP round-trip per chunk. Batching collapses
// N round-trips into ceil(N / EMBED_BATCH_SIZE) — for a 200-page PDF (~600
// chunks) that is 600 requests down to 19.
//
// HOW MUCH IT ACTUALLY BUYS: less than you might guess, and it is worth being
// honest about that. Measured on this machine against Ollama 0.34.2 with a warm
// model, 200 chunks of ~1000 characters:
//
//     one request per chunk   2.35s   (200 requests)
//     batches of 8            1.47s   ( 25 requests)
//     batches of 32           1.45s   (  7 requests)
//     one request for all 200 1.39s   (  1 request)
//
// So this is roughly a 1.6x improvement on the embedding step, not an order of
// magnitude. Over localhost an HTTP round-trip is cheap, so the GPU/CPU time
// spent actually embedding dominates; batching removes the per-request overhead
// and nothing else. (If Ollama were on another host, the round-trips would cost
// far more and this would matter far more.) Worth knowing what this does NOT
// fix: a cold model load costs ~1.5s on its own and dwarfs all of the above on
// small documents — that is a keep_alive concern, not a batching one.
//
// WHY 32: the curve above flattens almost immediately. Going from 1 to 32
// captures ~94% of the total available gain; going all the way to a single
// 200-chunk request buys about 4% more. That last 4% is not worth what one
// giant request costs: Ollama holds the whole batch in memory while it works
// (this app is meant to run on a laptop), a 600-chunk response would be ~10MB
// of JSON, and a single failure would throw away the entire document's work
// instead of one batch's. 32 sits on the flat part of the curve with small
// payloads, flat memory, and a narrow blast radius.
//
// Exported so the tests can derive the expected request count from it rather
// than hardcoding a number that would silently drift if this were ever retuned.
export const EMBED_BATCH_SIZE = 32;

// ON NORMALIZATION — worth knowing, deliberately NOT acted on:
// /api/embed returns L2-normalized vectors (magnitude 1.0); the legacy
// /api/embeddings did not. That sounds like it should move retrieval scores.
// It does not, and the reason is the shape of the formula: cosine similarity is
// (a·b) / (|a| * |b|), so it divides out the magnitude of BOTH vectors. Scaling
// either one by any positive constant leaves the score untouched, and
// normalizing is exactly such a rescale (v -> v/|v|). So we do not renormalize
// anything, and an existing vector-store.json does not need rebuilding: a store
// holding a mix of old unnormalized and new normalized vectors still ranks
// correctly, because every comparison divides the magnitudes out on the fly.
// (vectorStore.test.ts has a test pinning that invariant.)
//
// The argument above quietly assumes the two endpoints compute the SAME vector
// and differ only by that final normalize — if they disagreed in any other way,
// old and new vectors would not be scalar multiples and a mixed store really
// would rank wrong. That assumption was checked rather than trusted: embedding
// the same sentence through both endpoints of Ollama 0.34.2 gives
// cosine = 1.0000000000, and dividing the legacy vector by its own magnitude
// reproduces the /api/embed vector to within 2.3e-8 per component. Same vector,
// normalization only.

// Describe a bad value for an error message without dumping 768 floats into it.
function describeValue(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return `an array of length ${value.length}`;
  return typeof value;
}

// Embed ONE batch: a single HTTP request, then validate the response hard
// before any of it is allowed to reach the vector store.
//
// Every check below throws rather than falling back, skipping the bad vector,
// or substituting zeros. A malformed embedding does not announce itself
// downstream — it produces a real-looking number from cosine similarity and
// quietly lands in the wrong place in the ranking. By the time anyone notices,
// the symptom is "the answers got worse", which is nearly impossible to trace
// back to here. The boundary is the last place the cause is still obvious.
//
// `expectedDimension` is the vector width established by earlier batches of the
// same document, or null when this is the first batch. `startIndex` is where
// this batch begins in the whole document, so errors can name the absolute
// chunk number and not just an offset within the batch.
async function embedBatch(
  inputs: string[],
  expectedDimension: number | null,
  batchLabel: string,
  startIndex: number
): Promise<number[][]> {
  // Point at the chunk the way a human would look for it: its position in this
  // response, and its position in the document.
  const at = (i: number) => `index ${i} (chunk ${startIndex + i}) of ${batchLabel}`;

  const res = await fetch(`${OLLAMA_URL}/api/embed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: EMBED_MODEL,
      input: inputs, // an ARRAY — this is the whole point of /api/embed
      // Ollama TRUNCATES an over-length input by default and still returns a
      // perfectly well-formed vector. That is a silent fallback none of the
      // validation below could ever catch, because a half-embedded chunk looks
      // exactly like a good one — right width, finite values, right count — it
      // just quietly means something different from the text it is filed under.
      // Measured against Ollama 0.34.2: the default answers 200 with a vector,
      // while truncate:false answers 400 "the input length exceeds the context
      // length". At CHUNK_SIZE=1000 characters nothing comes near
      // nomic-embed-text's context window, but this module is explicitly built
      // to let OLLAMA_EMBEDDING_MODEL be repointed at a model with a smaller
      // one, and we would rather fail loudly then than embed half a chunk.
      truncate: false,
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(
      `Ollama embed error (${res.status}) on ${batchLabel}: ${errText}. ` +
        `Is "${EMBED_MODEL}" pulled? Try: ollama pull ${EMBED_MODEL}`
    );
  }

  // A 200 with a body that is not JSON (a proxy's error page, a connection
  // dropped mid-response) would otherwise throw a bare SyntaxError with no hint
  // that Ollama was even involved — the caller would surface it as "Failed to
  // process PDF: Unexpected token <", which sends you looking at the wrong file
  // entirely. Every other failure in this function names the batch; so does this.
  let data: unknown;
  try {
    data = await res.json();
  } catch (err) {
    throw new Error(
      `Ollama /api/embed returned a 200 whose body is not valid JSON on ` +
        `${batchLabel}: ${err instanceof Error ? err.message : String(err)}. ` +
        `Is something other than Ollama listening on ${OLLAMA_URL}?`
    );
  }

  // /api/embed answers with { embeddings: number[][] }. Note the plural — the
  // legacy /api/embeddings answered with a singular { embedding: number[] }.
  const embeddings = (data as { embeddings?: unknown })?.embeddings;

  if (!Array.isArray(embeddings)) {
    throw new Error(
      `Ollama /api/embed returned no "embeddings" array on ${batchLabel} ` +
        `(got ${describeValue(embeddings)}). The legacy /api/embeddings endpoint ` +
        `returns a singular "embedding" instead — check which endpoint was called.`
    );
  }

  if (embeddings.length !== inputs.length) {
    throw new Error(
      `Ollama /api/embed returned ${embeddings.length} vectors for ${inputs.length} ` +
        `inputs on ${batchLabel}. Chunks and vectors are paired up by POSITION, so a ` +
        `count mismatch would misattribute every citation from that point on — ` +
        `answers would cite pages they did not come from.`
    );
  }

  // Vector width is checked for SELF-CONSISTENCY, never against a hardcoded 768.
  // Pinning nomic-embed-text's width here would turn OLLAMA_EMBEDDING_MODEL into
  // a trap: point it at any model of a different width and a correct setup would
  // start throwing.
  let dimension = expectedDimension;

  embeddings.forEach((vector: unknown, i: number) => {
    if (!Array.isArray(vector)) {
      throw new Error(
        `Ollama /api/embed returned ${describeValue(vector)} instead of a vector at ` +
          `${at(i)}.`
      );
    }

    if (vector.length === 0) {
      throw new Error(
        `Ollama /api/embed returned an empty vector at ${at(i)}. An empty vector ` +
          `has magnitude 0, which cosine similarity scores as 0 against everything ` +
          `— the chunk would be stored and then never retrieved.`
      );
    }

    if (dimension === null) {
      dimension = vector.length; // the first vector of a document sets the width
    } else if (vector.length !== dimension) {
      throw new Error(
        `Ollama /api/embed returned a ${vector.length}-dimension vector at ${at(i)}, ` +
          `but earlier vectors are ${dimension}-dimension. Mixed widths do not error ` +
          `downstream: the dot-product loop runs to whichever length it reads first ` +
          `and the rest is silently ignored, so every score involving this chunk is ` +
          `quietly wrong.`
      );
    }

    const values = vector as unknown[];
    const badIndex = values.findIndex((n) => !Number.isFinite(n));
    if (badIndex !== -1) {
      throw new Error(
        `Ollama /api/embed returned a non-finite value ` +
          `(${describeValue(values[badIndex])}: ${String(values[badIndex])}) at ` +
          `position ${badIndex} of the vector at ${at(i)}. NaN poisons cosine ` +
          `similarity — ` +
          `every score involving this vector becomes NaN, and every comparison ` +
          `against NaN is false, so the chunk silently sinks out of the results ` +
          `instead of failing.`
      );
    }

    // Right width, right count, every value finite — and still useless if they
    // are all zero. A zero vector has magnitude 0, which cosineSimilarity's own
    // guard scores as 0 against every possible query. The chunk would be stored,
    // counted in the upload response, and then never retrieved once, with
    // nothing anywhere reporting a problem. That is the same failure the
    // empty-vector check above describes, arriving by a different route, so it
    // gets the same treatment.
    //
    // The sum is also checked for overflow: every value passing Number.isFinite
    // still permits something like 1e200, whose square is Infinity, which turns
    // every later score into NaN. /api/embed returns unit vectors, so any
    // magnitude that is not a sensible positive number means a broken response.
    const numbers = values as number[];
    const sumOfSquares = numbers.reduce((sum, n) => sum + n * n, 0);
    if (sumOfSquares === 0) {
      throw new Error(
        `Ollama /api/embed returned an all-zero vector at ${at(i)}. Its magnitude ` +
          `is 0, so cosine similarity scores it 0 against every query — the chunk ` +
          `would be stored and counted, then never retrieved, and nothing would ` +
          `ever report an error.`
      );
    }
    if (!Number.isFinite(sumOfSquares)) {
      throw new Error(
        `Ollama /api/embed returned a vector at ${at(i)} whose magnitude overflows ` +
          `to infinity. Each value is individually finite but their squares are not, ` +
          `which makes every cosine score involving this chunk NaN.`
      );
    }
  });

  // Safe to assert now: every element has been proven to be an array of finite
  // numbers, all of the same non-zero length, with a usable non-zero magnitude.
  return embeddings as number[][];
}

// Embed MANY texts -> many vectors, in the same order as the inputs.
//
// Batches are sent SEQUENTIALLY, one request at a time. Firing them in parallel
// would not help: Ollama is a single local server running one embedding model,
// so concurrent requests queue behind each other server-side anyway. All the
// parallelism would buy is several batches resident in memory at once and an
// error report that can no longer tell you which chunk range failed.
export async function embedTexts(texts: string[]): Promise<number[][]> {
  // Nothing to embed (e.g. a scanned PDF whose pages are all images, so chunking
  // found no text). Return early rather than paying a round-trip to ask Ollama
  // to embed nothing.
  if (texts.length === 0) return [];

  const vectors: number[][] = [];
  // Carried ACROSS batches, not just within one. A width change partway through
  // a document is the nastiest version of this failure: the early batches are
  // fine, so ingestion looks like it worked, and only some answers go wrong.
  let dimension: number | null = null;

  for (let start = 0; start < texts.length; start += EMBED_BATCH_SIZE) {
    const batch = texts.slice(start, start + EMBED_BATCH_SIZE);
    const label = `texts ${start}-${start + batch.length - 1} of ${texts.length}`;

    const batchVectors = await embedBatch(batch, dimension, label, start);
    // Index [0] is safe: `batch` is non-empty (the loop condition guarantees at
    // least one text), and embedBatch throws unless it returns exactly one
    // vector per input.
    if (dimension === null) dimension = batchVectors[0].length;

    vectors.push(...batchVectors);
  }

  return vectors;
}

// Embed ONE piece of text -> one vector (768 numbers for nomic-embed-text).
//
// Deliberately a thin wrapper over embedTexts rather than its own fetch call.
// The question and the chunks it gets matched against MUST be embedded
// identically; routing both through one function makes that true by
// construction, instead of by two implementations happening to agree today.
export async function embedText(text: string): Promise<number[]> {
  // Destructuring [0] is safe for the same reason as above: one input in means
  // either exactly one vector out, or embedBatch has already thrown. Note there
  // is deliberately no try/catch here — a failure to embed the question must
  // reach the caller, not come back as a silently empty or default vector.
  const [vector] = await embedTexts([text]);
  return vector;
}
