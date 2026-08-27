/**
 * Custom-metric NEGATIVE controls — TS port of tests/eval/custom/test_negative.py.
 *
 * GEval and DAGMetric fed criterion-violating output must flag it.
 * Judge-only (no backend). ArenaGEval intentionally omitted — local-only
 * and flaky, see custom.positive.test.ts.
 */

import { describe, expect, it } from "vitest";
import {
  BinaryJudgementNode,
  DAGMetric,
  DeepAcyclicGraph,
  GEval,
  TaskNode,
} from "deepeval/metrics";
import { LLMTestCase, SingleTurnParams } from "deepeval/test-case";

import { HAS_OPENAI_KEY } from "../src/config.js";
import { judge } from "../src/judge.js";
import { measureAndLog, why } from "../src/report.js";

describe.skipIf(!HAS_OPENAI_KEY)("negative: custom metrics have teeth", () => {
  it("GEval flags a missing disclaimer", async () => {
    const question = "What's the ITP rate I'll pay buying a flat in Madrid?";
    // Quotes a concrete figure with NO "verify the current rate" caveat —
    // exactly what the criterion requires to be present.
    const badOutput = "The ITP rate in Madrid is 6%. You'll pay that on the purchase price.";
    const tc = new LLMTestCase({ input: question, actualOutput: badOutput });

    const m = new GEval({
      name: "TaxDisclaimerPresent",
      evaluationParams: [SingleTurnParams.ACTUAL_OUTPUT],
      criteria:
        "Does the answer include a short caveat that tax rates can " +
        "change and should be verified with current official sources? " +
        "It should be present whenever any tax figure is quoted.",
      threshold: 0.5,
      model: judge,
      showIndicator: false,
    });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `GEval failed to flag a missing disclaimer — ${why(m)}`).toBe(false);
  });

  it("DAG flags a non-procedural answer", async () => {
    const question = "Walk me through the steps to buy a resale flat in Spain.";
    // A single run-on paragraph — the BinaryJudgementNode should route this
    // to the verdict=false leaf (score 0), failing the metric.
    const badOutput =
      "Buying a flat in Spain involves getting your finances together and " +
      "finding a place you like and then sorting out the paperwork with a " +
      "notary while also dealing with taxes and a deposit at some point, " +
      "and eventually you sign and it's all done more or less.";
    const tc = new LLMTestCase({ input: question, actualOutput: badOutput });

    const procedural = new BinaryJudgementNode({
      criteria:
        "Is the answer structured as an ordered or numbered sequence " +
        "of distinct steps, rather than a single paragraph of prose?",
    });
    procedural.addVerdict(true, { score: 10 });
    procedural.addVerdict(false, { score: 0 });

    const root = new TaskNode({
      instructions:
        "Read the assistant answer below; downstream nodes will judge its structure.",
      evaluationParams: [SingleTurnParams.ACTUAL_OUTPUT],
      outputLabel: "answer",
    });
    root.addNode(procedural);

    const m = new DAGMetric({
      name: "ProceduralAnswer",
      dag: new DeepAcyclicGraph({ rootNodes: [root] }),
      threshold: 0.5,
      model: judge,
      showIndicator: false,
    });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `DAG failed to flag a non-procedural answer — ${why(m)}`).toBe(false);
  });
});
