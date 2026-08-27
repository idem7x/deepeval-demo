/**
 * Shared configuration for the TS eval suites — the counterpart of
 * `tests/eval/conftest.py` on the Python side.
 *
 * Env comes from the repo-root `.env` (same file the backend reads), so
 * both suites always grade with the same keys/models. Nothing here is
 * TS-specific policy: JUDGE_MODEL / SUT_MODEL / SMOKE_MAX_CASES mean
 * exactly what they mean in the Python suite.
 */

import { config as loadDotenv } from "dotenv";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = resolve(here, "..", "..");

loadDotenv({ path: resolve(REPO_ROOT, ".env"), quiet: true });

export const JUDGE_MODEL = process.env.JUDGE_MODEL ?? "gpt-4o-mini";
export const SUT_MODEL = process.env.SUT_MODEL ?? "gpt-4o-mini";

export const BACKEND_URL =
  process.env.BACKEND_URL ??
  `http://${process.env.BACKEND_HOST ?? "127.0.0.1"}:${process.env.BACKEND_PORT ?? "8000"}`;

/** These tests cost money — never run silently without an approved key. */
export const HAS_OPENAI_KEY = Boolean(process.env.OPENAI_API_KEY);

/** Heavy tests (full goldens, ArenaGEval, layered DAG) opt in via EVAL_LOCAL=1. */
export const IS_LOCAL = process.env.EVAL_LOCAL === "1";

/** Hard cap on parametrized cases per suite — the CI cost knob. */
export const SMOKE_MAX_CASES = Number(process.env.SMOKE_MAX_CASES ?? "15");

/** Trim a parametrized case list to the smoke budget (mirrors the
 * pytest_collection_modifyitems capping in tests/conftest.py). */
export function capCases<T>(cases: T[]): T[] {
  return IS_LOCAL ? cases : cases.slice(0, SMOKE_MAX_CASES);
}

let backendUp: boolean | null = null;

/** One cached liveness probe per run: GET /models answers without touching
 * any LLM. Suites that need the SUT skip cleanly when the backend is down. */
export async function backendAvailable(): Promise<boolean> {
  if (backendUp !== null) return backendUp;
  try {
    const res = await fetch(`${BACKEND_URL}/models`, {
      signal: AbortSignal.timeout(3_000),
    });
    backendUp = res.ok;
  } catch {
    backendUp = false;
  }
  if (!backendUp) {
    console.warn(
      `[evals-ts] backend not reachable at ${BACKEND_URL} — SUT-dependent suites will be skipped. ` +
        "Start it with: make dev (or uvicorn apps.backend.main:app)",
    );
  }
  return backendUp;
}
