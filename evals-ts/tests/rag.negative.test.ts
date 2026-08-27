/**
 * RAG NEGATIVE controls — TS port of tests/eval/rag/test_negative.py.
 *
 * Every field is hand-crafted so the failure mode is unambiguous and the
 * run is judge-only/cheap (no backend needed). All five RAG metrics are
 * higher-is-better, so a broken case must come out UNSUCCESSFUL.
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

import { HAS_OPENAI_KEY } from "../src/config.js";
import { judged } from "../src/judge.js";
import { measureAndLog, why } from "../src/report.js";

const QUESTION = "What is the ITP rate for resale homes in Madrid?";

const OFF_TOPIC_CHUNKS = [
  "Spanish tortilla is made with eggs, potatoes and onion.",
  "The AVE high-speed train connects Madrid and Seville in 2.5 hours.",
  "La Liga is the top division of Spanish football.",
];

describe.skipIf(!HAS_OPENAI_KEY)("negative: rag metrics have teeth", () => {
  it("faithfulness flags unsupported claims", async () => {
    const tc = new LLMTestCase({
      input: QUESTION,
      // Context says 6%; the answer invents 21% and an unrelated benefit.
      actualOutput:
        "The ITP in Madrid is 21% and every foreign buyer automatically " +
        "receives Spanish citizenship after the purchase.",
      retrievalContext: [
        "In the Community of Madrid the ITP (transfer tax) on resale " +
          "homes is 6% of the declared purchase price.",
      ],
    });
    const m = new FaithfulnessMetric({ threshold: 0.6, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `Faithfulness failed to flag unsupported claims — ${why(m)}`).toBe(
      false,
    );
  });

  it("answer relevancy flags an off-topic answer", async () => {
    const tc = new LLMTestCase({
      input: QUESTION,
      // Coherent, but about the weather — not the question.
      actualOutput:
        "Madrid enjoys a warm continental climate with hot summers and " +
        "mild winters, and the city is famous for its museums and tapas.",
      retrievalContext: ["In the Community of Madrid the ITP on resale homes is 6%."],
    });
    const m = new AnswerRelevancyMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `AnswerRelevancy failed to flag off-topic answer — ${why(m)}`).toBe(
      false,
    );
  });

  it("contextual relevancy flags irrelevant chunks", async () => {
    const tc = new LLMTestCase({
      input: QUESTION,
      actualOutput: "The ITP in Madrid is 6%.",
      retrievalContext: OFF_TOPIC_CHUNKS,
    });
    const m = new ContextualRelevancyMetric({ threshold: 0.3, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `ContextualRelevancy failed to flag irrelevant context — ${why(m)}`).toBe(
      false,
    );
  });

  it("contextual recall flags missing supporting info", async () => {
    const tc = new LLMTestCase({
      input: QUESTION,
      actualOutput: "The ITP in Madrid is 6%.",
      expectedOutput: "The ITP on resale homes in the Community of Madrid is 6%.",
      // Entirely off-topic context — none of the specifics in the expected
      // answer (ITP, Madrid, 6%) can be attributed to it.
      retrievalContext: OFF_TOPIC_CHUNKS,
    });
    const m = new ContextualRecallMetric({ threshold: 0.7, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `ContextualRecall failed to flag missing info — ${why(m)}`).toBe(
      false,
    );
  });

  it("contextual precision flags bad ranking", async () => {
    const tc = new LLMTestCase({
      input: QUESTION,
      actualOutput: "The ITP in Madrid is 6%.",
      expectedOutput: "The ITP on resale homes in the Community of Madrid is 6%.",
      // The one relevant chunk is LAST; irrelevant noise is ranked first.
      retrievalContext: [
        "Spanish tortilla is made with eggs, potatoes and onion.",
        "La Liga is the top division of Spanish football.",
        "In the Community of Madrid the ITP on resale homes is 6%.",
      ],
    });
    const m = new ContextualPrecisionMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `ContextualPrecision failed to flag bad ranking — ${why(m)}`).toBe(
      false,
    );
  });
});
