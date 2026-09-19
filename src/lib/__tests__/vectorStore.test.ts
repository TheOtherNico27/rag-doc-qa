// src/lib/__tests__/vectorStore.test.ts
// Tests for the from-scratch vector store: the cosine similarity math, the
// atomic replaceStore, the persisted file format, and search()'s refusal to
// score a query it cannot honestly compare.
//
// fs IS MOCKED FOR THIS ENTIRE FILE. That matters: the store is module-level
// state backed by a real vector-store.json at the project root, so exercising it
// for real would overwrite whatever document the developer currently has
// ingested. With fs replaced, writes are captured in memory and the module loads
// from a fake file we control — which also makes the load path itself testable
// instead of something we have to avoid touching.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { cosineSimilarity } from "@/lib/vectorStore";
import type { Chunk } from "@/lib/chunking";

// vi.hoisted so this object exists before the mocked module is first imported;
// the fs mock closes over it, and it survives vi.resetModules() because it lives
// here rather than inside the mock.
const fsState = vi.hoisted(() => ({
  file: null as string | null, // null = no store file on disk
  writes: [] as string[],
  failWrites: false, // simulate a full disk / read-only FS / AV lock
  mtimeMs: 0, // bumped whenever the fake file changes, so freshness can see it
  reads: 0, // counts readFileSync, to prove we do NOT re-read needlessly
  statError: null as string | null, // e.g. "EBUSY" — a lock, not a missing file
  readError: null as string | null, // bytes unreadable right now, but still valid
  unlinkError: null as string | null, // delete refused for a reason other than ENOENT
}));

// Build the kind of error Node throws from fs, which carries a `code`.
function fsError(code: string): NodeJS.ErrnoException {
  const err: NodeJS.ErrnoException = new Error(`${code}: simulated`);
  err.code = code;
  return err;
}

// Typed against the real module so that if vectorStore ever starts calling
// another fs export, this stops compiling instead of silently handing back
// undefined and failing somewhere confusing at runtime.
type MockedFs = Pick<
  typeof import("fs"),
  "existsSync" | "readFileSync" | "writeFileSync" | "statSync" | "unlinkSync"
>;

vi.mock("fs", (): MockedFs => ({
  existsSync: () => fsState.file !== null,
  // readFileSync and statSync are both overloaded, and one overload of each
  // returns something we are not modelling (a Buffer; a full Stats instance), so
  // a direct cast is rejected. vectorStore only calls readFileSync with "utf-8"
  // and only reads .mtimeMs/.size off statSync, hence the widening. The MockedFs
  // return type above still catches a newly-used fs export, which is the point.
  readFileSync: (() => {
    if (fsState.readError) throw fsError(fsState.readError);
    fsState.reads += 1;
    return fsState.file ?? "";
  }) as unknown as MockedFs["readFileSync"],
  // Real statSync throws ENOENT for a missing file rather than returning
  // anything, which is the distinction currentStamp() depends on.
  statSync: (() => {
    if (fsState.statError) throw fsError(fsState.statError);
    if (fsState.file === null) throw fsError("ENOENT");
    return { mtimeMs: fsState.mtimeMs, size: fsState.file.length };
  }) as unknown as MockedFs["statSync"],
  // Real unlinkSync throws ENOENT when there is nothing to delete, which
  // clearStoredDocument() must treat as success rather than failure.
  unlinkSync: (() => {
    if (fsState.unlinkError) throw fsError(fsState.unlinkError);
    if (fsState.file === null) throw fsError("ENOENT");
    fsState.file = null;
    fsState.mtimeMs += 1000;
  }) as unknown as MockedFs["unlinkSync"],
  writeFileSync: (_path: unknown, data: unknown) => {
    if (fsState.failWrites) throw new Error("EACCES: simulated write failure");
    fsState.writes.push(String(data));
    // A real write becomes visible to the next reader, so the fake one must too
    // — otherwise the freshness tests would be testing a fiction.
    fsState.file = String(data);
    fsState.mtimeMs += 1000;
  },
}));

// Replace the fake file the way an external writer would: new content, new mtime.
function setFile(contents: string | null): void {
  fsState.file = contents;
  fsState.mtimeMs += 1000;
}

type StoreModule = typeof import("@/lib/vectorStore");

// A fresh copy of the module, so its load-from-disk runs against whatever
// fsState / env the test just set up. This is how "restart the app" is spelled.
async function loadStore(): Promise<StoreModule> {
  vi.resetModules();
  return import("@/lib/vectorStore");
}

function chunk(i: number): Chunk {
  return { text: `chunk ${i}`, page: i + 1, chunkIndex: i };
}

const lastWrite = (): string => fsState.writes[fsState.writes.length - 1];

const originalModel = process.env.OLLAMA_EMBEDDING_MODEL;

beforeEach(() => {
  fsState.file = null;
  fsState.writes.length = 0;
  fsState.failWrites = false;
  fsState.mtimeMs = 0;
  fsState.reads = 0;
  fsState.statError = null;
  fsState.readError = null;
  fsState.unlinkError = null;
  delete process.env.OLLAMA_EMBEDDING_MODEL;
});

afterEach(() => {
  if (originalModel === undefined) delete process.env.OLLAMA_EMBEDDING_MODEL;
  else process.env.OLLAMA_EMBEDDING_MODEL = originalModel;
});

describe("cosineSimilarity", () => {
  it("scores identical vectors as 1", () => {
    // Arrange
    const v = [1, 2, 3];

    // Act
    const score = cosineSimilarity(v, v);

    // Assert
    expect(score).toBeCloseTo(1);
  });

  it("scores orthogonal vectors as 0", () => {
    expect(cosineSimilarity([1, 0, 0], [0, 1, 0])).toBeCloseTo(0);
  });

  it("scores opposite vectors as -1", () => {
    expect(cosineSimilarity([1, 2, 3], [-1, -2, -3])).toBeCloseTo(-1);
  });

  it("ranks a closer vector above a more distant one", () => {
    const query = [1, 0];

    expect(cosineSimilarity(query, [1, 0.1])).toBeGreaterThan(
      cosineSimilarity(query, [0.1, 1])
    );
  });

  it("returns 0 rather than NaN when either vector is all zeros", () => {
    // The magnitude guard exists for exactly this. Without it the division is
    // 0/0 = NaN, and NaN compares false against everything, so a poisoned chunk
    // would sort unpredictably instead of scoring last.
    expect(cosineSimilarity([0, 0, 0], [1, 2, 3])).toBe(0);
    expect(cosineSimilarity([1, 2, 3], [0, 0, 0])).toBe(0);
    expect(cosineSimilarity([0, 0, 0], [0, 0, 0])).toBe(0);
  });

  it("is unchanged by the scale of either vector", () => {
    // THIS is the invariant that lets src/lib/embeddings.ts switch to
    // /api/embed without rebuilding vector-store.json. The new endpoint returns
    // L2-normalized vectors and the old one did not, but cosine divides out the
    // magnitude of both sides, so scaling either vector by any positive constant
    // leaves the score identical — and normalizing is just such a rescale.
    const a = [1, 2, 3];
    const b = [4, 5, 6];
    const baseline = cosineSimilarity(a, b);

    expect(cosineSimilarity(a.map((n) => n * 5), b)).toBeCloseTo(baseline);
    expect(cosineSimilarity(a, b.map((n) => n * 0.01))).toBeCloseTo(baseline);

    // ...including when both sides are normalized to unit length, which is
    // exactly what /api/embed hands back.
    const unit = (v: number[]): number[] => {
      const mag = Math.sqrt(v.reduce((s, n) => s + n * n, 0));
      return v.map((n) => n / mag);
    };
    expect(cosineSimilarity(unit(a), unit(b))).toBeCloseTo(baseline);
  });

  it("does not mutate the vectors it is given", () => {
    const a = [1, 2, 3];
    const b = [4, 5, 6];

    cosineSimilarity(a, b);

    expect(a).toEqual([1, 2, 3]);
    expect(b).toEqual([4, 5, 6]);
  });
});

describe("replaceStore", () => {
  it("stores the chunks it is given", async () => {
    const store = await loadStore();

    store.replaceStore([chunk(0), chunk(1)], [[1, 0, 0], [0, 1, 0]]);

    expect(store.size()).toBe(2);
  });

  it("replaces the previous document rather than appending to it", async () => {
    // v1 holds one document at a time; a second upload must not leave the first
    // document's chunks behind to contaminate answers.
    const store = await loadStore();

    store.replaceStore([chunk(0)], [[1, 0, 0]]);
    store.replaceStore([chunk(1), chunk(2)], [[0, 1, 0], [0, 0, 1]]);

    expect(store.size()).toBe(2);
  });

  it("leaves the previous document intact when the new one fails validation", async () => {
    // THE atomicity test. The old clear()-then-addChunks() pair would have wiped
    // the store to disk before the failure, leaving it empty — neither the old
    // document nor the new one, and nothing saying so.
    const store = await loadStore();
    store.replaceStore([chunk(0)], [[1, 0, 0]]);

    expect(() =>
      store.replaceStore([chunk(1), chunk(2)], [[0, 1, 0]])
    ).toThrow(/2 chunks but 1 embeddings/);

    expect(store.size()).toBe(1);
    expect(store.search([1, 0, 0])[0].text).toBe("chunk 0");
  });

  it("rejects embeddings whose widths disagree, without mutating the store", async () => {
    // embedTexts already guarantees one width per document, but replaceStore is
    // exported and that invariant lives in another module. A store whose recorded
    // dimension describes only some of its contents is the exact condition that
    // makes search() return NaN for the rest.
    const store = await loadStore();
    store.replaceStore([chunk(0)], [[1, 0, 0]]);

    expect(() =>
      store.replaceStore([chunk(1), chunk(2)], [[1, 0, 0], [1, 0]])
    ).toThrow(/chunk 1 is 2-dimension but earlier chunks are 3-dimension/);

    expect(store.size()).toBe(1);
    expect(store.search([1, 0, 0])[0].text).toBe("chunk 0");
  });

  it("rejects an embedding that is not a usable vector", async () => {
    const store = await loadStore();

    expect(() => store.replaceStore([chunk(0)], [[]])).toThrow(
      /chunk 0 has no usable embedding/
    );
  });

  it("fails the ingest — and keeps the old document — when the write fails", async () => {
    // A write failure used to be swallowed, on the reasoning that the app still
    // worked in memory. That reasoning does not survive per-route module copies:
    // memory here is the UPLOAD route's memory, and the query route can only see
    // the file. A document that did not reach disk is not ingested, so this must
    // throw rather than report success while queries cite the previous document.
    const store = await loadStore();
    store.replaceStore([chunk(0)], [[1, 0, 0]]);

    fsState.failWrites = true;

    expect(() => store.replaceStore([chunk(1)], [[0, 1, 0]])).toThrow(/EACCES/);

    // The previous document is untouched — not half-replaced, not emptied.
    expect(store.size()).toBe(1);
    expect(store.search([1, 0, 0])[0].text).toBe("chunk 0");
  });

  it("records the model and dimension next to the vectors", async () => {
    process.env.OLLAMA_EMBEDDING_MODEL = "test-embed-model";
    const store = await loadStore();

    store.replaceStore([chunk(0)], [[1, 0, 0]]);

    const written = JSON.parse(lastWrite());
    expect(written.version).toBe(1);
    expect(written.model).toBe("test-embed-model");
    expect(written.dimension).toBe(3);
    expect(written.chunks).toHaveLength(1);
  });
});

describe("loading from disk", () => {
  it("starts empty when there is no store file", async () => {
    const store = await loadStore();

    expect(store.size()).toBe(0);
  });

  it("reads back a store it wrote itself", async () => {
    process.env.OLLAMA_EMBEDDING_MODEL = "test-embed-model";
    const first = await loadStore();
    first.replaceStore([chunk(0), chunk(1)], [[1, 0, 0], [0, 1, 0]]);

    // Simulate a restart: the file it just wrote is what the next load reads.
    fsState.file = lastWrite();
    const second = await loadStore();

    expect(second.size()).toBe(2);
    expect(() => second.search([1, 0, 0])).not.toThrow();
  });

  it("migrates a legacy bare-array file and recovers its width", async () => {
    // The pre-metadata format: a naked array, no version, no model, no
    // dimension. It has to keep working, or upgrading would silently discard a
    // document somebody already ingested.
    fsState.file = JSON.stringify([
      { text: "old", page: 1, chunkIndex: 0, embedding: [1, 0, 0] },
    ]);

    const store = await loadStore();

    expect(store.size()).toBe(1);
    // Width was never written down, but it is recoverable from the vectors, so
    // the check still works on a legacy store...
    expect(() => store.search([1, 0, 0])).not.toThrow();
    expect(() => store.search([1, 0])).toThrow(/Stored vectors are 3-dimension/);
    // ...and the error is honest about what it could not verify.
    expect(() => store.search([1, 0])).toThrow(/never recorded/);
  });

  it("starts empty when the object format has no usable chunks array", async () => {
    fsState.file = JSON.stringify({ version: 1, model: "m", dimension: 3 });

    const store = await loadStore();

    expect(store.size()).toBe(0);
  });

  it("rejects a file whose recorded dimension contradicts its vectors", async () => {
    // The recorded dimension is a claim; the vectors are the fact. Disagreement
    // means something wrote the file without maintaining its own metadata, so
    // neither number can be trusted.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    fsState.file = JSON.stringify({
      version: 1,
      model: "test-embed-model",
      dimension: 768,
      chunks: [{ text: "a", page: 1, chunkIndex: 0, embedding: [1, 0, 0] }],
    });

    const store = await loadStore();

    expect(store.size()).toBe(0);
    expect(quiet).toHaveBeenCalled();
    quiet.mockRestore();
  });

  it("rejects a store whose chunks disagree on width", async () => {
    // Would otherwise pass the query-side width check (which compares against
    // chunk 0) and then score NaN against the narrower chunk — a citation with a
    // blank score and no error anywhere.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    fsState.file = JSON.stringify([
      { text: "a", page: 1, chunkIndex: 0, embedding: [1, 0, 0] },
      { text: "b", page: 2, chunkIndex: 1, embedding: [1, 0] },
    ]);

    const store = await loadStore();

    expect(store.size()).toBe(0);
    quiet.mockRestore();
  });

  it("rejects a store whose FIRST chunk is malformed but whose others are fine", async () => {
    // The nastiest variant: sampling only chunk 0 would yield a null dimension,
    // and a null dimension switches the width check off for the WHOLE store — one
    // bad entry disabling the guarantee for all the good ones.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    fsState.file = JSON.stringify([
      { text: "bad", page: 1, chunkIndex: 0 }, // no embedding at all
      { text: "good", page: 2, chunkIndex: 1, embedding: [1, 0, 0] },
    ]);

    const store = await loadStore();

    expect(store.size()).toBe(0);
    quiet.mockRestore();
  });

  it("starts empty on a corrupt file instead of throwing at import", async () => {
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    fsState.file = "{ this is not json";

    const store = await loadStore();

    expect(store.size()).toBe(0);
    expect(quiet).toHaveBeenCalled();
    quiet.mockRestore();
  });
});

describe("clearStoredDocument", () => {
  // Called once per server start from instrumentation.ts, so a restart is
  // indistinguishable from a first-ever run instead of quietly still holding the
  // last document.

  it("empties the store and removes the file", async () => {
    const store = await loadStore();
    store.replaceStore([chunk(0)], [[1, 0, 0]]);
    expect(store.size()).toBe(1);

    store.clearStoredDocument();

    expect(store.size()).toBe(0);
    expect(fsState.file).toBeNull();
  });

  it("is a no-op when there is no file yet", async () => {
    // A first-ever boot is the normal case, not an error: unlinkSync throws
    // ENOENT and that has to count as success.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    const store = await loadStore();

    expect(() => store.clearStoredDocument()).not.toThrow();

    expect(store.size()).toBe(0);
    expect(quiet).not.toHaveBeenCalled(); // ENOENT is not worth logging
    quiet.mockRestore();
  });

  it("does not take the server down when the delete is refused", async () => {
    // Startup must not fail over this. The worst case is that a document
    // survives the restart, which is exactly the old behaviour.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    const store = await loadStore();
    store.replaceStore([chunk(0)], [[1, 0, 0]]);
    fsState.unlinkError = "EPERM";

    expect(() => store.clearStoredDocument()).not.toThrow();

    expect(quiet).toHaveBeenCalled();
    quiet.mockRestore();
  });

  it("leaves a later upload working normally", async () => {
    // The clear must not wedge the store — uploading after it has to behave
    // exactly like uploading on a fresh install.
    const store = await loadStore();
    store.replaceStore([chunk(0)], [[1, 0, 0]]);
    store.clearStoredDocument();

    store.replaceStore([chunk(5)], [[0, 1, 0]]);

    expect(store.size()).toBe(1);
    expect(store.search([0, 1, 0])[0].text).toBe("chunk 5");
  });

  it("is visible to another module copy, which is the point", async () => {
    // instrumentation.ts runs in the server process; the route bundles each hold
    // their own copy of this module and can only see the FILE. So the delete has
    // to be observable through a fresh load, not just in local state.
    const first = await loadStore();
    first.replaceStore([chunk(0)], [[1, 0, 0]]);
    first.clearStoredDocument();

    const second = await loadStore();

    expect(second.size()).toBe(0);
  });
});

describe("staying in sync with the file on disk", () => {
  // THE regression tests for the stale-read bug. Next.js gives each route
  // handler its own bundled copy of this module, so the copy behind /api/query
  // does not see the copy behind /api/upload replacing the store — it only sees
  // the file change. These tests stand in for that: the module loads, something
  // ELSE rewrites the file, and the module must notice.

  // The recorded model has to match what the freshly imported module will read
  // from the environment, or search() rejects the query as incomparable before
  // freshness is ever exercised — which is the comparability guard doing its job.
  const TEST_MODEL = "test-embed-model";

  beforeEach(() => {
    process.env.OLLAMA_EMBEDDING_MODEL = TEST_MODEL;
  });

  const storeFile = (text: string, embedding: number[]) =>
    JSON.stringify({
      version: 1,
      model: TEST_MODEL,
      dimension: embedding.length,
      chunks: [{ text, page: 1, chunkIndex: 0, embedding }],
    });

  it("search() picks up a document written after the module loaded", async () => {
    setFile(storeFile("old document", [1, 0, 0]));
    const store = await loadStore();
    expect(store.search([1, 0, 0])[0].text).toBe("old document");

    // Another route bundle replaces the document behind our back.
    setFile(storeFile("new document", [0, 1, 0]));

    expect(store.search([0, 1, 0])[0].text).toBe("new document");
  });

  it("size() picks up a document written after the module loaded", async () => {
    // The query route gates on size() before searching, so a stale size means
    // "No document loaded" for a document that very much is.
    const store = await loadStore();
    expect(store.size()).toBe(0);

    setFile(storeFile("arrived later", [1, 0, 0]));

    expect(store.size()).toBe(1);
  });

  it("notices a replacement even when the file size is identical", async () => {
    // Same length, different content — so size alone cannot tell them apart and
    // the mtime half of the fingerprint has to carry it.
    setFile(storeFile("aaaa", [1, 0, 0]));
    const store = await loadStore();
    expect(store.search([1, 0, 0])[0].text).toBe("aaaa");

    setFile(storeFile("bbbb", [1, 0, 0]));

    expect(store.search([1, 0, 0])[0].text).toBe("bbbb");
  });

  it("notices a replacement even when the mtime is identical", async () => {
    // The other half: two writes inside the same filesystem clock tick.
    setFile(storeFile("first", [1, 0, 0]));
    const store = await loadStore();
    expect(store.search([1, 0, 0])[0].text).toBe("first");

    fsState.file = storeFile("second and rather longer", [1, 0, 0]); // no mtime bump

    expect(store.search([1, 0, 0])[0].text).toBe("second and rather longer");
  });

  it("does not re-read the file when nothing has changed", async () => {
    // Being correct must not mean parsing a multi-megabyte file on every query.
    setFile(storeFile("stable", [1, 0, 0]));
    const store = await loadStore();
    const readsAfterLoad = fsState.reads;

    store.size();
    store.search([1, 0, 0]);
    store.search([1, 0, 0]);

    expect(fsState.reads).toBe(readsAfterLoad);
  });

  it("does not re-read its own write", async () => {
    const store = await loadStore();
    const readsAfterLoad = fsState.reads;

    store.replaceStore([chunk(0)], [[1, 0, 0]]);
    store.size();

    expect(fsState.reads).toBe(readsAfterLoad);
  });

  it("clears the store when the file is deleted underneath it", async () => {
    setFile(storeFile("here for now", [1, 0, 0]));
    const store = await loadStore();
    expect(store.size()).toBe(1);

    setFile(null);

    expect(store.size()).toBe(0);
  });

  it("does not mistake a locked file for a deleted one", async () => {
    // existsSync returns false for ANY error, so an existsSync-based check would
    // read a virus scanner's momentary lock as deletion and wipe a good store.
    // A non-ENOENT stat error must surface, never silently empty the store.
    setFile(storeFile("still here", [1, 0, 0]));
    const store = await loadStore();
    expect(store.size()).toBe(1);

    fsState.statError = "EBUSY";
    expect(() => store.size()).toThrow(/EBUSY/);

    // ...and once the lock clears, the document is still there. It was never
    // thrown away — which is the whole point.
    fsState.statError = null;
    expect(store.size()).toBe(1);
  });

  it("keeps serving the loaded store when the bytes are briefly unreadable", async () => {
    // Failing to read bytes is not the same as those bytes being bad. Treating
    // it as corruption would pin the stamp, and since the file never changes the
    // stamp never changes — the store would stay empty forever over a blip.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    setFile(storeFile("valid content", [1, 0, 0]));
    const store = await loadStore();

    setFile(storeFile("newer content", [1, 0, 0]));
    fsState.readError = "EBUSY";

    // The reload is attempted and fails, so the previous document is retained
    // rather than the store being emptied.
    expect(store.size()).toBe(1);
    expect(store.search([1, 0, 0])[0].text).toBe("valid content");

    // Crucially, it is RETRIED rather than written off.
    fsState.readError = null;
    expect(store.search([1, 0, 0])[0].text).toBe("newer content");
    quiet.mockRestore();
  });

  it("picks up a valid file that replaces a corrupt one", async () => {
    // The flip side of not re-reading a corrupt file: a later good write must
    // still be noticed, because its stamp differs.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    setFile("{ not json");
    const store = await loadStore();
    expect(store.size()).toBe(0);

    setFile(storeFile("recovered", [1, 0, 0]));

    expect(store.size()).toBe(1);
    expect(store.search([1, 0, 0])[0].text).toBe("recovered");
    quiet.mockRestore();
  });

  it("does not re-read a corrupt file on every query", async () => {
    // A corrupt file will not repair itself; re-parsing and re-logging it on
    // every request would be noise rather than diligence.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    setFile("{ not json");
    const store = await loadStore();
    const readsAfterLoad = fsState.reads;

    store.size();
    store.size();

    expect(store.size()).toBe(0);
    expect(fsState.reads).toBe(readsAfterLoad);
    quiet.mockRestore();
  });
});

describe("search", () => {
  it("returns the k most similar chunks, most similar first", async () => {
    const store = await loadStore();
    store.replaceStore(
      [chunk(0), chunk(1), chunk(2)],
      [[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]]
    );

    const results = store.search([1, 0, 0], 2);

    expect(results).toHaveLength(2);
    expect(results.map((r) => r.text)).toEqual(["chunk 0", "chunk 2"]);
    expect(results[0].score).toBeGreaterThan(results[1].score);
  });

  it("carries the page number through to the result", async () => {
    // Citations are only provable because the page rides along with the vector.
    const store = await loadStore();
    store.replaceStore([chunk(6)], [[1, 0, 0]]);

    expect(store.search([1, 0, 0])[0].page).toBe(7);
  });

  it("throws when the query vector is a different width than the store", async () => {
    // Without this, dotProduct loops to the query's length: a shorter query
    // yields a partial score, a longer one yields NaN. Neither errors.
    const store = await loadStore();
    store.replaceStore([chunk(0)], [[1, 0, 0]]);

    expect(() => store.search([1, 0, 0, 0])).toThrow(
      /Stored vectors are 3-dimension but .* produced a 4-dimension query vector/
    );
  });

  it("throws when the embedding model changed since the document was ingested", async () => {
    // The case a width check alone CANNOT catch: two different models, both
    // emitting 3-dimension vectors, in completely unrelated spaces.
    process.env.OLLAMA_EMBEDDING_MODEL = "model-a";
    const before = await loadStore();
    before.replaceStore([chunk(0)], [[1, 0, 0]]);
    fsState.file = lastWrite();

    process.env.OLLAMA_EMBEDDING_MODEL = "model-b";
    const after = await loadStore();

    expect(after.size()).toBe(1);
    expect(() => after.search([1, 0, 0])).toThrow(
      /embedded with "model-a".*now "model-b"/
    );
  });

  it("does not block a query against an empty store", async () => {
    // Nothing to be incomparable with, so nothing to refuse. The query route
    // handles the empty case with its own friendlier message.
    const store = await loadStore();

    expect(() => store.search([1, 2, 3, 4, 5])).not.toThrow();
    expect(store.search([1, 2, 3])).toEqual([]);
  });
});
