// src/lib/__tests__/embeddings.test.ts
// Tests for the batched Ollama embedding client.
//
// fetch is stubbed in every test, so NOTHING here needs a running Ollama — the
// suite has to pass on a clean clone with only Node installed. That also lets us
// hand the client malformed responses on purpose, which is the only practical
// way to prove the validation actually fires: a real server will not produce a
// truncated batch or a NaN on demand.

import { describe, it, expect, afterEach, vi } from "vitest";
import { embedText, embedTexts, EMBED_BATCH_SIZE } from "@/lib/embeddings";

type EmbedRequest = { model: string; input: string[]; truncate?: boolean };

// Build a real Response, not a hand-rolled fake, so res.ok / res.json() /
// res.text() behave exactly as they will against Ollama.
function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

// A synthetic embedding. Only the shape matters to the code under test; these
// are 3 wide rather than nomic's 768 purely to keep the tests readable.
function vector(width = 3, seed = 0): number[] {
  return Array.from({ length: width }, (_, i) => (seed + i + 1) / 10);
}

// Stand in for the Ollama server. `handler` decides what each request gets back,
// which is what makes the error-path tests possible.
function stubFetch(handler: (req: EmbedRequest, callIndex: number) => Response) {
  const sent: EmbedRequest[] = [];
  const urls: string[] = [];
  let callIndex = 0;

  const fetchMock = vi.fn(async (url: unknown, init?: RequestInit) => {
    const req = JSON.parse(String(init?.body)) as EmbedRequest;
    urls.push(String(url));
    sent.push(req);
    return handler(req, callIndex++);
  });

  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, sent, urls };
}

// A well-behaved server: exactly one correctly-shaped vector per input.
const healthy =
  (width = 3) =>
  (req: EmbedRequest): Response =>
    jsonResponse({ embeddings: req.input.map((_, i) => vector(width, i)) });

// Generate n distinct chunk texts, each encoding its own position.
function texts(n: number): string[] {
  return Array.from({ length: n }, (_, i) => `c${i}`);
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("EMBED_BATCH_SIZE", () => {
  it("is a positive whole number of texts per request", () => {
    expect(Number.isInteger(EMBED_BATCH_SIZE)).toBe(true);
    expect(EMBED_BATCH_SIZE).toBeGreaterThan(0);
  });
});

describe("embedTexts — request shape", () => {
  it("posts an input ARRAY to /api/embed, not a prompt to the legacy endpoint", async () => {
    // The whole point of the change: /api/embed takes `input: string[]`, while
    // the legacy /api/embeddings took a single `prompt` string.
    const { fetchMock, sent, urls } = stubFetch(healthy());

    await embedTexts(["alpha", "beta"]);

    expect(urls[0].endsWith("/api/embed")).toBe(true);
    expect(Array.isArray(sent[0].input)).toBe(true);
    expect(sent[0].input).toEqual(["alpha", "beta"]);
    expect(sent[0]).not.toHaveProperty("prompt");
    expect(fetchMock.mock.calls[0][1]?.method).toBe("POST");
  });

  it("opts out of Ollama's silent input truncation", async () => {
    // Ollama truncates an over-length input by default and still returns a
    // well-formed vector — a silent fallback no response validation can detect,
    // because a half-embedded chunk is shaped exactly like a good one.
    const { sent } = stubFetch(healthy());

    await embedTexts(["alpha"]);

    expect(sent[0].truncate).toBe(false);
  });

  it("names the configured embedding model in every request", async () => {
    const { sent } = stubFetch(healthy());

    await embedTexts(texts(EMBED_BATCH_SIZE + 1));

    expect(sent).toHaveLength(2);
    for (const req of sent) {
      expect(req.model).toBeTruthy();
    }
  });
});

describe("embedTexts — batching", () => {
  it("makes no request at all for an empty input list", async () => {
    // A scanned PDF can chunk to nothing. Asking Ollama to embed nothing is a
    // round-trip spent to learn what we already know.
    const { fetchMock } = stubFetch(healthy());

    await expect(embedTexts([])).resolves.toEqual([]);

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("sends exactly one request when everything fits in one batch", async () => {
    const { fetchMock } = stubFetch(healthy());

    await embedTexts(texts(EMBED_BATCH_SIZE));

    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("splits into one request per batch, with the remainder in the last", async () => {
    // Arrange: two full batches plus a single leftover text.
    const input = texts(EMBED_BATCH_SIZE * 2 + 1);
    const { fetchMock, sent } = stubFetch(healthy());

    // Act
    const vectors = await embedTexts(input);

    // Assert: three requests, sized [full, full, 1].
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(sent.map((r) => r.input.length)).toEqual([
      EMBED_BATCH_SIZE,
      EMBED_BATCH_SIZE,
      1,
    ]);
    // ...and between them they carried every input exactly once, in order.
    expect(sent.flatMap((r) => r.input)).toEqual(input);
    expect(vectors).toHaveLength(input.length);
  });

  it("returns vectors in input order across batch boundaries", async () => {
    // Each fake vector encodes the position of the text it came from, so a
    // reordering or an off-by-one batch would show up here. The trailing 1 keeps
    // the magnitude non-zero: position 0 would otherwise encode as [0,0,0], which
    // the all-zero-vector check rightly rejects.
    const input = texts(EMBED_BATCH_SIZE + 5);
    stubFetch((req) =>
      jsonResponse({
        embeddings: req.input.map((t) => [Number(t.slice(1)), 0, 1]),
      })
    );

    const vectors = await embedTexts(input);

    expect(vectors.map((v) => v[0])).toEqual(input.map((_, i) => i));
  });

  it("sends batches sequentially, never two in flight at once", async () => {
    // Arrange: count concurrent requests, yielding to the event loop mid-request
    // so a Promise.all implementation would definitely overlap and be caught.
    let inFlight = 0;
    let maxInFlight = 0;

    const fetchMock = vi.fn(async (_url: unknown, init?: RequestInit) => {
      const req = JSON.parse(String(init?.body)) as EmbedRequest;
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await new Promise((resolve) => setTimeout(resolve, 0));
      inFlight -= 1;
      return jsonResponse({ embeddings: req.input.map((_, i) => vector(3, i)) });
    });
    vi.stubGlobal("fetch", fetchMock);

    // Act
    await embedTexts(texts(EMBED_BATCH_SIZE * 3));

    // Assert
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(maxInFlight).toBe(1);
  });
});

describe("embedText", () => {
  it("goes through the same batched path as embedTexts", async () => {
    // One code path for questions and chunks is what keeps them in the same
    // vector space, so this asserts the single request really is a batch of one.
    const { fetchMock, sent, urls } = stubFetch(healthy(4));

    const result = await embedText("what is this document about?");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(urls[0].endsWith("/api/embed")).toBe(true);
    expect(sent[0].input).toEqual(["what is this document about?"]);
    expect(result).toHaveLength(4);
  });
});

describe("embedTexts — response validation", () => {
  it("throws with the status and a pull hint when Ollama rejects the request", async () => {
    stubFetch(
      () => new Response("model 'nomic-embed-text' not found", { status: 404 })
    );

    await expect(embedTexts(["a"])).rejects.toThrow(
      /Ollama embed error \(404\).*ollama pull/
    );
  });

  it("throws when the response has no embeddings array", async () => {
    // This is the shape the LEGACY /api/embeddings returns — singular
    // "embedding". Catching it names the exact mistake instead of failing later
    // with "cannot read property length of undefined".
    stubFetch(() => jsonResponse({ embedding: [0.1, 0.2, 0.3] }));

    await expect(embedTexts(["a"])).rejects.toThrow(/no "embeddings" array/);
  });

  it("throws when the vector count does not match the input count", async () => {
    // Silently accepting this would shift every chunk-to-vector pairing after
    // the gap, so citations would point at the wrong pages.
    stubFetch(() => jsonResponse({ embeddings: [vector(3)] }));

    await expect(embedTexts(["a", "b"])).rejects.toThrow(
      /returned 1 vectors for 2 inputs/
    );
  });

  it("throws when an element is not a vector at all", async () => {
    stubFetch(() => jsonResponse({ embeddings: ["not-a-vector"] }));

    await expect(embedTexts(["a"])).rejects.toThrow(
      /instead of a vector at index 0/
    );
  });

  it("throws on an empty vector", async () => {
    // Magnitude 0 scores 0 against everything, so the chunk would be stored and
    // then never retrieved — invisible unless you go looking.
    stubFetch(() => jsonResponse({ embeddings: [[]] }));

    await expect(embedTexts(["a"])).rejects.toThrow(/empty vector at index 0/);
  });

  it("throws when vector widths disagree within one response", async () => {
    stubFetch(() => jsonResponse({ embeddings: [vector(3), vector(2)] }));

    await expect(embedTexts(["a", "b"])).rejects.toThrow(
      /2-dimension vector at index 1.*3-dimension/
    );
  });

  it("throws when a later batch changes the vector width", async () => {
    // The nastiest variant: the first batches succeed, so ingestion looks fine
    // and only some answers come out wrong. Width is carried across batches
    // precisely to catch this.
    stubFetch((req, callIndex) =>
      jsonResponse({
        embeddings: req.input.map((_, i) => vector(callIndex === 0 ? 3 : 4, i)),
      })
    );

    await expect(embedTexts(texts(EMBED_BATCH_SIZE + 1))).rejects.toThrow(
      /4-dimension vector at index 0.*3-dimension/
    );
  });

  it("throws on a null in place of a number", async () => {
    // JSON has no NaN literal — JSON.stringify(NaN) emits null, so null is how
    // a NaN actually arrives over the wire.
    stubFetch(() => jsonResponse({ embeddings: [[0.1, null, 0.3]] }));

    await expect(embedTexts(["a"])).rejects.toThrow(
      /non-finite value.*position 1 of the vector at index 0/
    );
  });

  it("throws on a numeric string in place of a number", async () => {
    // Looks harmless and is not: "0.2" would coerce in arithmetic, but it means
    // the server is not sending what we think it is.
    stubFetch(() => jsonResponse({ embeddings: [[0.1, "0.2", 0.3]] }));

    await expect(embedTexts(["a"])).rejects.toThrow(
      /non-finite value.*position 1 of the vector at index 0/
    );
  });

  it("throws on an all-zero vector", async () => {
    // The subtlest of these: right width, right count, every value finite — and
    // magnitude 0, which cosineSimilarity scores as 0 against every query. The
    // chunk would be stored, counted in the upload response, and then never
    // retrieved once, with nothing anywhere reporting a problem.
    stubFetch(() => jsonResponse({ embeddings: [[0, 0, 0]] }));

    await expect(embedTexts(["a"])).rejects.toThrow(/all-zero vector/);
  });

  it("throws when a vector's magnitude overflows to infinity", async () => {
    // Each value passes Number.isFinite, but their squares do not: 1e200 squared
    // is Infinity, which makes every later cosine score NaN.
    stubFetch(() => jsonResponse({ embeddings: [[1e200, 1e200, 1e200]] }));

    await expect(embedTexts(["a"])).rejects.toThrow(/overflows to infinity/);
  });

  it("throws when embeddings is null", async () => {
    stubFetch(() => jsonResponse({ embeddings: null }));

    await expect(embedTexts(["a"])).rejects.toThrow(/no "embeddings" array/);
  });

  it("throws when the top-level body is not an object", async () => {
    // A number, a bare string, an array, JSON null: property access on each
    // yields undefined rather than throwing, so all four land on the same check.
    for (const body of [42, "a string", [], null]) {
      stubFetch(() => jsonResponse(body));
      await expect(embedTexts(["a"])).rejects.toThrow(/no "embeddings" array/);
    }
  });

  it("throws with batch context when a 200 response is not valid JSON", async () => {
    // A proxy error page, or a connection dropped mid-response. Without the
    // guard this is a bare SyntaxError that never mentions Ollama, and the
    // upload route surfaces it as "Failed to process PDF: Unexpected token <",
    // which sends you looking at the wrong file entirely.
    stubFetch(() => new Response("<html>502 Bad Gateway</html>", { status: 200 }));

    await expect(embedTexts(["a"])).rejects.toThrow(
      /not valid JSON on texts 0-0 of 1/
    );
  });

  it("reports the absolute chunk number, not just the batch-local index", async () => {
    // With 600 chunks in flight, "index 3" is ambiguous across 19 batches. The
    // failing vector here is at local index 3 of the SECOND batch, so the error
    // has to name chunk 35.
    stubFetch((req, callIndex) =>
      jsonResponse({
        embeddings: req.input.map((_, i) =>
          callIndex === 1 && i === 3 ? [0, 0, 0] : vector(3, i)
        ),
      })
    );

    await expect(embedTexts(texts(EMBED_BATCH_SIZE + 10))).rejects.toThrow(
      new RegExp(`index 3 \\(chunk ${EMBED_BATCH_SIZE + 3}\\)`)
    );
  });

  it("lets a failure reach the caller of embedText rather than swallowing it", async () => {
    // A question that cannot be embedded must surface as an error, never as an
    // empty or default vector that would silently retrieve nonsense.
    stubFetch(() => jsonResponse({ embeddings: [] }));

    await expect(embedText("why did this fail?")).rejects.toThrow(
      /returned 0 vectors for 1 inputs/
    );
  });

  it("names the failing batch range in the error", async () => {
    // With 600 chunks in flight, "something went wrong" is not actionable;
    // the chunk range is what makes the failure diagnosable.
    stubFetch((req, callIndex) =>
      callIndex === 0
        ? jsonResponse({ embeddings: req.input.map((_, i) => vector(3, i)) })
        : jsonResponse({ embeddings: [] })
    );

    await expect(embedTexts(texts(EMBED_BATCH_SIZE + 2))).rejects.toThrow(
      new RegExp(`texts ${EMBED_BATCH_SIZE}-${EMBED_BATCH_SIZE + 1}`)
    );
  });
});
