import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["tests/**/*.test.ts"],
    // Judge/SUT calls are live LLM requests; a RAG case can chain
    // retrieval + generation + 5 judge calls.
    testTimeout: 180_000,
    hookTimeout: 300_000,
    // One suite at a time keeps cost + rate limits predictable, matching
    // how the pytest suite runs. Cases inside a file still run serially.
    fileParallelism: false,
    reporters: ["verbose"],
  },
});
