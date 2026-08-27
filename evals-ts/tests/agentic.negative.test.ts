/**
 * Agentic NEGATIVE controls — TS port of tests/eval/agentic/test_negative.py.
 *
 * Hand-crafted failing tool traces; all three metrics are higher-is-better,
 * so a broken trace must come out UNSUCCESSFUL.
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

const TASK =
  "Find me a flat in Madrid under €400,000 and tell me my monthly " +
  "mortgage at 70% LTV over 25 years.";

// A trace that calls the WRONG tool and ducks half the task.
const WRONG_CALLS = [
  new ToolCall({
    name: "region_info",
    inputParameters: { region: "Madrid" },
    output: { avg_price_per_m2: 4200, trend: "stable" },
  }),
];

const DUCKING_ANSWER =
  "Madrid market: average price per m² is €4,200; trend is stable. " +
  "I don't have a mortgage figure for you.";

describe.skipIf(!HAS_OPENAI_KEY)("negative: task completion has teeth", () => {
  it("flags wrong tool + half-answered task", async () => {
    const tc = new LLMTestCase({
      input: TASK,
      actualOutput: DUCKING_ANSWER,
      toolsCalled: WRONG_CALLS,
    });
    const m = new TaskCompletionMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `TaskCompletion failed to flag incomplete task — ${why(m)}`).toBe(
      false,
    );
  });
});

describe("negative: tool correctness has teeth", () => {
  it("flags wrong tool selection (deterministic)", async () => {
    const tc = new LLMTestCase({
      input: TASK,
      actualOutput: DUCKING_ANSWER,
      toolsCalled: [new ToolCall({ name: "region_info" })],
      expectedTools: [new ToolCall({ name: "search_listings" }), new ToolCall({ name: "mortgage_calc" })],
    });
    // Deterministic check — no LLM. None of the expected tools were called,
    // so the matched fraction is 0.0, well below threshold=1.0.
    const m = new ToolCorrectnessMetric({
      threshold: 1.0,
      shouldExactMatch: false,
      shouldConsiderOrdering: false,
      showIndicator: false,
    });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `ToolCorrectness failed to flag wrong tools — ${why(m)}`).toBe(false);
  });
});

describe.skipIf(!HAS_OPENAI_KEY)("negative: argument correctness has teeth", () => {
  it("flags malformed arguments", async () => {
    // Right tools, but arguments contradict the task: wrong region, a price
    // cap 25x over budget, an absurd 900% LTV and a negative term.
    const badCalls = [
      new ToolCall({
        name: "search_listings",
        inputParameters: { region: "Barcelona", max_price_eur: 10_000_000, type: "castle" },
        output: [{ id: "BCN-1", price: 9_500_000, area: "Eixample" }],
      }),
      new ToolCall({
        name: "mortgage_calc",
        inputParameters: { price_eur: 9_500_000, ltv_percent: 900, term_years: -25, rate_percent: 3.4 },
        output: { monthly_eur: -42, total_interest_eur: 0 },
      }),
    ];
    const tc = new LLMTestCase({
      input: TASK,
      actualOutput: "Here is a €9.5M castle in Barcelona at 900% LTV over -25 years.",
      toolsCalled: badCalls,
    });
    const m = new ArgumentCorrectnessMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `ArgumentCorrectness failed to flag bad args — ${why(m)}`).toBe(
      false,
    );
  });
});
