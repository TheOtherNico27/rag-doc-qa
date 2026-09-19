// vitest.config.mts
// Test setup for this project's PURE logic: chunking, the from-scratch cosine
// math, and the embedding client (with fetch mocked). Per .claude/rules/workflow.md
// there are no component tests, no E2E, and no test is allowed to require a
// running Ollama — the suite must pass on a clean clone with nothing installed
// but Node.

import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    // Reads the "paths" map straight out of tsconfig.json so tests resolve
    // "@/..." exactly the way the app does — same import specifier, same file.
    // Keeping tsconfig as the single source of truth means the alias cannot
    // drift between the app build and the test run, and it handles the
    // two-target mapping ("@/*" -> "./src/*" AND "./*") that a hand-written
    // alias cannot express.
    //
    // Vite 8 does this natively. The usual advice (and what older guides still
    // say) is to add the vite-tsconfig-paths plugin for this — as of Vite 8
    // that is a dependency we do not need.
    tsconfigPaths: true,
  },
  test: {
    // "node", not "jsdom": everything under test here is server-side logic.
    // The Next.js Vitest guide reaches for jsdom because it assumes React
    // component tests; we have none, so jsdom (and React Testing Library,
    // and @vitejs/plugin-react) are four more dependencies we get to skip.
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
