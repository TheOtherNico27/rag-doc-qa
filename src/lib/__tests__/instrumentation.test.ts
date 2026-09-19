// src/lib/__tests__/instrumentation.test.ts
// Covers register()'s two guards. Everything else new in this change has a
// mutation-verified test; this was the gap.
//
// The guards are small but their failure modes are not: an inverted runtime
// check would reach for fs on the Edge runtime, and a broken once-per-process
// check could delete a document the user uploaded seconds ago. Both silent.
//
// @/lib/vectorStore is mocked outright, so no real file is touched — this
// verifies the control flow around the clear, not the clear itself (which
// vectorStore.test.ts covers).

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

vi.mock("@/lib/vectorStore", () => ({
  clearStoredDocument: vi.fn(),
}));

// Must match the key in instrumentation.ts. Deliberately re-declared rather than
// imported: if that string ever changes, these tests should start failing rather
// than silently following it.
const CLEARED = Symbol.for("rag-doc-qa.store-cleared-this-process");

async function callRegister() {
  const { register } = await import("@/instrumentation");
  await register();
  const { clearStoredDocument } = await import("@/lib/vectorStore");
  return vi.mocked(clearStoredDocument);
}

beforeEach(() => {
  // The marker is process-wide by design, so it leaks between tests unless this
  // clears it — which is itself a small demonstration that it does persist.
  delete (globalThis as unknown as Record<symbol, unknown>)[CLEARED];
  vi.resetModules();
  vi.clearAllMocks();
});

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("register", () => {
  it("does nothing on the Edge runtime, which has no fs", async () => {
    vi.stubEnv("NEXT_RUNTIME", "edge");

    const clearStoredDocument = await callRegister();

    expect(clearStoredDocument).not.toHaveBeenCalled();
  });

  it("clears the stored document on the Node runtime", async () => {
    vi.stubEnv("NEXT_RUNTIME", "nodejs");

    const clearStoredDocument = await callRegister();

    expect(clearStoredDocument).toHaveBeenCalledTimes(1);
  });

  it("clears at most once per process, however often it is called", async () => {
    // The safety property. If a future Next release re-invoked register() on a
    // hot reload, a second clear would wipe a document uploaded mid-session.
    vi.stubEnv("NEXT_RUNTIME", "nodejs");
    await callRegister();

    const { register } = await import("@/instrumentation");
    await register();
    await register();

    const { clearStoredDocument } = await import("@/lib/vectorStore");
    expect(vi.mocked(clearStoredDocument)).toHaveBeenCalledTimes(1);
  });

  it("does not take the server down if clearing throws", async () => {
    // Next waits for register() before serving requests, so a rejection here
    // would be a failed boot. Losing the clear is the lesser evil.
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubEnv("NEXT_RUNTIME", "nodejs");
    const { clearStoredDocument } = await import("@/lib/vectorStore");
    vi.mocked(clearStoredDocument).mockImplementationOnce(() => {
      throw new Error("EPERM: simulated");
    });

    const { register } = await import("@/instrumentation");
    await expect(register()).resolves.toBeUndefined();

    expect(quiet).toHaveBeenCalled();
    quiet.mockRestore();
  });
});
