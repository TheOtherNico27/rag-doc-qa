// instrumentation.ts
// Next.js calls register() once when a new server instance starts, and waits for
// it to finish before handling any requests. That makes it the right — and only
// correct — place to reset per-session state.
//
// WHY THIS EXISTS: this app answers questions about ONE document at a time. The
// browser shows "Choose File" on a fresh load, but vector-store.json used to
// survive a server restart, so the server would still be holding the previous
// PDF and would answer questions about a document the user never uploaded in
// this session. Clearing it here makes a restart mean what it looks like it
// means.
//
// WHY NOT AT MODULE LOAD in vectorStore.ts: each route handler gets its own
// bundled copy of that module (see the ensureFresh() comment there), so its
// module init runs once PER BUNDLE, at whatever moment that bundle is first
// compiled. Clearing there would delete a document uploaded seconds earlier, the
// first time some other route happened to warm up.

// A process-wide marker, not a module-level one. Symbol.for() puts the key in
// the cross-realm registry, so it survives this module being re-instantiated —
// which means the clear happens at most once per PROCESS, however many times
// register() is invoked.
//
// Belt and braces, knowingly. Next 16.2.7 already guarantees this on its own:
// registerInstrumentation() in
// next/dist/server/lib/router-utils/instrumentation-globals.external.js memoizes
// the call in a module-scoped promise, and hot-reloader-turbopack.js excludes
// instrumentation files from hot-swap, so editing this file forces a real
// process restart rather than a re-invocation. The published docs say only that
// register() runs "once when a new Next.js server instance is initiated" and are
// silent on hot reload, so the guarantee we are leaning on is an implementation
// detail, not a contract. The downside if it ever changed is that a hot reload
// would delete a document mid-session; this guard costs two lines and removes
// that possibility, so it stays.
const CLEARED = Symbol.for("rag-doc-qa.store-cleared-this-process");

export async function register(): Promise<void> {
  // instrumentation runs in both the Node.js and Edge runtimes, and the Edge
  // runtime has no fs. Bail before importing anything that needs it.
  if (process.env.NEXT_RUNTIME !== "nodejs") return;

  const globals = globalThis as unknown as Record<symbol, boolean | undefined>;
  if (globals[CLEARED]) return;
  globals[CLEARED] = true;

  // Next waits for register() to finish before the server accepts requests, so
  // anything thrown here risks taking startup down with it. Failing to clear an
  // old document is a nuisance; refusing to boot over it is not a trade worth
  // making. Same reasoning as the guard around the module-load path in
  // vectorStore.ts — this just applies it at the layer that can actually reject.
  try {
    // Imported dynamically, inside the guard, so the vector store — and its fs
    // dependency — is never pulled into an Edge bundle.
    const { clearStoredDocument } = await import("@/lib/vectorStore");
    clearStoredDocument();
  } catch (err) {
    console.error("Could not clear the stored document at startup:", err);
  }
}
