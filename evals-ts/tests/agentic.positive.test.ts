/**
 * Agentic metric suite — TS port of tests/eval/agentic/test_positive.py.
 *
 * Hand-crafted `toolsCalled` traces (no live agent loop) demonstrate the
 * metrics deterministically and cheaply; a real agent plugs into the same
 * API later without changes.
 *
 * PORT NOTE: in TS, passing `availableTools` to ToolCorrectnessMetric adds
 * an LLM tool-*selection* judgement on top of the deterministic match. The
 * Python suite relied on the deterministic behaviour, so we omit
 * `availableTools` here to keep those tests judge-free.
 */

import { describe, expect, it } from "vitest";
import {
  ArgumentCorrectnessMetric,
  TaskCompletionMetric,
  ToolCorrectnessMetric,
} from "deepeval/metrics";
import { LLMTestCase, ToolCall } from "deepeval/test-case";

import { HAS_OPENAI_KEY } from "../src/config.js";
import { judged } from "../src/judge.js";
import { measureAndLog, why } from "../src/report.js";

// Task: "Find me a flat in Madrid under 400k and tell me my monthly mortgage
// at 70% LTV over 25 years." — a good agent calls 2 tools in sequence.

const TASK =
  "Find me a flat in Madrid under €400,000 and tell me my monthly " +
  "mortgage at 70% LTV over 25 years.";

const GOOD_CALLS = [
  new ToolCall({
    name: "search_listings",
    inputParameters: { region: "Madrid", max_price_eur: 400_000, type: "piso" },
    output: [
      { id: "MAD-1", price: 385_000, area: "Chamberí" },
      { id: "MAD-2", price: 390_000, area: "Salamanca" },
    ],
  }),
  new ToolCall({
    name: "mortgage_calc",
    inputParameters: { price_eur: 385_000, ltv_percent: 70, term_years: 25, rate_percent: 3.4 },
    output: { monthly_eur: 1336, total_interest_eur: 131_700 },
  }),
];

const BAD_CALLS = [
  new ToolCall({
    name: "region_info", // wrong tool — answers the wrong question
    inputParameters: { region: "Madrid" },
    output: { avg_price_per_m2: 4200, trend: "stable" },
  }),
];

const GOOD_ANSWER =
  "Two flats in Madrid under €400k: a 385k flat in Chamberí and a 390k flat " +
  "in Salamanca. On the cheaper one (385k) at 70% LTV over 25 years, your " +
  "monthly mortgage at a 3.4% fixed rate is about €1,336.";

const BAD_ANSWER =
  "Madrid market: average price per m² is €4,200; trend is stable. " +
  "I don't have a mortgage figure for you.";

// ---------------------------------------------------------------------------
// TaskCompletion — judge decides "did the agent answer the task?"
// ---------------------------------------------------------------------------

describe.skipIf(!HAS_OPENAI_KEY)("agentic: task completion", () => {
  it("good path passes", async () => {
    const tc = new LLMTestCase({
      input: TASK,
      actualOutput: GOOD_ANSWER,
      toolsCalled: GOOD_CALLS,
    });
    const m = new TaskCompletionMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });

  it("bad path is flagged", async () => {
    // Negative case: the wrong tool is called, the answer ducks the
    // mortgage part. TaskCompletion should flag this — assert FAILURE.
    const tc = new LLMTestCase({
      input: TASK,
      actualOutput: BAD_ANSWER,
      toolsCalled: BAD_CALLS,
    });
    const m = new TaskCompletionMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `TaskCompletion was meant to fail — ${why(m)}`).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Tool correctness — the right tools were called (deterministic, no LLM)
// ---------------------------------------------------------------------------

describe("agentic: tool correctness", () => {
  it("matches expected tools", async () => {
    const tc = new LLMTestCase({
      input: "search for Madrid flats under 400k and compute the mortgage",
      actualOutput: GOOD_ANSWER,
      toolsCalled: GOOD_CALLS,
      expectedTools: [new ToolCall({ name: "search_listings" }), new ToolCall({ name: "mortgage_calc" })],
    });
    const m = new ToolCorrectnessMetric({
      threshold: 1.0,
      shouldExactMatch: false,
      shouldConsiderOrdering: false,
      showIndicator: false,
    });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Argument correctness — were the tool arguments well-formed?
// ---------------------------------------------------------------------------

describe.skipIf(!HAS_OPENAI_KEY)("agentic: argument correctness", () => {
  it("well-formed arguments pass", async () => {
    const tc = new LLMTestCase({
      input: TASK,
      actualOutput: GOOD_ANSWER,
      toolsCalled: GOOD_CALLS,
    });
    const m = new ArgumentCorrectnessMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});
