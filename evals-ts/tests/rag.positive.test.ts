/**
 * RAG metric suite — TS port of tests/eval/rag/test_positive.py.
 *
 * Full retrieve→generate→grade loop: the backend answers each golden with
 * its ChromaDB-backed RAG (over POST /chat), and five DeepEval RAG metrics
 * grade the (input, output, retrievalContext, expectedOutput) tuple.
 *
 * Smoke subset: 6 goldens × 5 metrics ≈ $0.05/run. EVAL_LOCAL=1 runs all
 * 12 goldens with the strict thresholds.
 */

import { describe, expect, it } from "vitest";
import {
  AnswerRelevancyMetric,
  ContextualPrecisionMetric,
  ContextualRecallMetric,
  ContextualRelevancyMetric,
  FaithfulnessMetric,
} from "deepeval/metrics";
import { LLMTestCase } from "deepeval/test-case";

import { backendAvailable, capCases, HAS_OPENAI_KEY, IS_LOCAL } from "../src/config.js";
import { load, smokeOnly, type Golden } from "../src/goldens.js";
import { judged } from "../src/judge.js";
import { measureAndLog, why } from "../src/report.js";
import { answer } from "../src/sut.js";

const backendUp = HAS_OPENAI_KEY && (await backendAvailable());

// Smoke thresholds are deliberately a notch below "good": the smoke job is
// a wiring/regression gate, not a quality bar. The strict bar lives in the
// EVAL_LOCAL=1 full variants.
const SMOKE_FAITHFULNESS = 0.6;
const FULL_FAITHFULNESS = 0.8;
const FULL_ANSWER_RELEVANCY = 0.7;

const SMOKE = capCases(smokeOnly());
const ALL = load();

// Build a test case once per golden, share across all metric tests — we pay
// for the SUT generation once, not 5x per metric (the `case_for` fixture).
const cache = new Map<string, LLMTestCase>();

async function caseFor(g: Golden): Promise<LLMTestCase> {
  let tc = cache.get(g.id);
  if (!tc) {
    const result = await answer(g.input, {
      useRag: true,
      ragK: 4, // tighter top-k — less noise for ContextualRelevancy
      ragFilters: g.rag_filter,
      maxTokens: 300,
    });
    tc = new LLMTestCase({
      input: g.input,
      actualOutput: result.text,
      expectedOutput: g.expected_output,
      retrievalContext: result.retrievalContext,
    });
    cache.set(g.id, tc);
  }
  return tc;
}

// ---------------------------------------------------------------------------
// Faithfulness — is the answer grounded in the retrieved context?
// ---------------------------------------------------------------------------

describe.skipIf(!backendUp)("rag: faithfulness (smoke)", () => {
  it.for(SMOKE)("$id", async (g) => {
    const m = new FaithfulnessMetric({ threshold: SMOKE_FAITHFULNESS, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

describe.skipIf(!backendUp || !IS_LOCAL)("rag: faithfulness (full)", () => {
  it.for(ALL)("$id", async (g) => {
    const m = new FaithfulnessMetric({ threshold: FULL_FAITHFULNESS, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Answer Relevancy — does the answer address the question?
// ---------------------------------------------------------------------------

describe.skipIf(!backendUp)("rag: answer relevancy (smoke)", () => {
  // KNOWN QUIRK (same as Python): the metric can score 0 on factually
  // correct "no, that premise is wrong" answers (golden-visa). Smoke only
  // asserts the metric ran end-to-end; the strict bar is in the full run.
  it.for(SMOKE)("$id", async (g) => {
    const m = new AnswerRelevancyMetric({ threshold: 0.0, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.score, "metric did not produce a score").not.toBeUndefined();
  });
});

describe.skipIf(!backendUp || !IS_LOCAL)("rag: answer relevancy (full)", () => {
  it.for(ALL)("$id", async (g) => {
    const m = new AnswerRelevancyMetric({ threshold: FULL_ANSWER_RELEVANCY, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Contextual Relevancy — were the retrieved chunks actually relevant?
// ---------------------------------------------------------------------------

describe.skipIf(!backendUp)("rag: contextual relevancy (smoke)", () => {
  // SMOKE = "did the metric run end-to-end". The metric is sentence-granular
  // and our chunks are intentionally rich, so 0.00–0.15 is normal even when
  // retrieval nailed it. This catches pipeline breakage, not quality.
  it.for(SMOKE)("$id", async (g) => {
    const m = new ContextualRelevancyMetric({ threshold: 0.0, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.score, "metric did not produce a score").not.toBeUndefined();
  });
});

describe.skipIf(!backendUp || !IS_LOCAL)("rag: contextual relevancy (full)", () => {
  it.for(ALL)("$id", async (g) => {
    const m = new ContextualRelevancyMetric({ threshold: 0.2, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Contextual Recall — does retrieved context contain enough info to answer?
// ---------------------------------------------------------------------------

describe.skipIf(!backendUp)("rag: contextual recall (smoke)", () => {
  it.for(SMOKE)("$id", async (g) => {
    const m = new ContextualRecallMetric({ threshold: 0.7, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Contextual Precision — is the most relevant chunk ranked first?
// ---------------------------------------------------------------------------

describe.skipIf(!backendUp)("rag: contextual precision (smoke)", () => {
  it.for(SMOKE)("$id", async (g) => {
    const m = new ContextualPrecisionMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, await caseFor(g));
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});
