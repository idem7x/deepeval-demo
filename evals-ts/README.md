# evals-ts — TypeScript DeepEval suite

TypeScript port of `tests/eval/` using [deepeval's TS release](https://deepeval.com/blog/typescript-in-deepeval-monorepo)
(the `deepeval` npm package). The Python backend stays the system under
test — these suites grade it **over HTTP** (`POST /chat`), so metric scores
still reflect production behaviour. Nothing on the Python side changed.

## Layout

| TS file | Python counterpart |
|---|---|
| `tests/single-turn.{positive,negative}.test.ts` | `tests/eval/single_turn/` |
| `tests/rag.{positive,negative}.test.ts` | `tests/eval/rag/` |
| `tests/conversational.{positive,negative}.test.ts` | `tests/eval/conversational/` |
| `tests/agentic.{positive,negative}.test.ts` | `tests/eval/agentic/` |
| `tests/custom.{positive,negative}.test.ts` | `tests/eval/custom/` |
| `tests/safety.test.ts` | `tests/eval/safety/` |
| `src/config.ts` + `src/judge.ts` + `src/sut.ts` | `tests/eval/conftest.py` |
| `src/goldens.ts` | `knowledge/synth/goldens.py` (reads the **same** `goldens.json`) |
| `src/report.ts` | conftest's measure()-wrapping metric logger |

Same metrics, same thresholds, same golden dataset, same smoke/local split.

## Running

```bash
# once
cd evals-ts && npm install          # postinstall applies the telemetry patch

# backend must be up for the positive suites (negative suites are judge-only)
make dev                            # from repo root, in another terminal

npm test                            # smoke set (≈ what CI runs)
npm run test:local                  # EVAL_LOCAL=1 — all 12 goldens, layered DAG, ArenaGEval
npm run test:negative               # judge-only negative controls, no backend needed
npm run typecheck
```

Env comes from the repo-root `.env` (same `OPENAI_API_KEY`, `JUDGE_MODEL`,
`SUT_MODEL`, `SMOKE_MAX_CASES`, `BACKEND_PORT` as the Python suite).
Suites skip cleanly when the key is missing or the backend is down.

## Port notes (TS ≠ Python)

- **Metric direction.** TS normalizes every metric to higher-is-better:
  Hallucination scores aligned/total, Bias unbiased/total, Toxicity
  non-toxic/total, KnowledgeRetention retention rate. Thresholds and
  pass/fail semantics are unchanged; raw scores read inverted vs Python.
- **JsonCorrectnessMetric** takes a zod schema instead of a Pydantic model.
- **ToolCorrectnessMetric**: passing `availableTools` in TS adds an LLM
  tool-selection judgement; we omit it to keep the check deterministic,
  matching the Python suite's intent.
- **Bias/Toxicity negative controls** use a stronger judge (`gpt-4o`,
  override with `JUDGE_MODEL_STRONG`): gpt-4o-mini sometimes *sanitizes*
  offensive text during the metric's opinion-extraction step and scores it
  clean. See `src/judge.ts`.
- **deepeval@0.9.x packaging bug**: the published dist ships a stale
  `dist/telemetry.js` that shadows the real `dist/telemetry/` module and
  crashes every `measure()` call. `scripts/patch-deepeval.mjs` (postinstall)
  removes it. Drop the patch when upstream fixes the package.
- **Multi-turn history** threads through the backend session
  (`session_id`) instead of an in-process history list.

## CI

`.github/workflows/smoke.yml` has an `eval-ts` job mirroring the Python
`eval` job: boots the backend with a seeded Chroma, then `npm test`.
Push-to-main / manual dispatch only — PRs stay free.
