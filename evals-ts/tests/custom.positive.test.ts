/**
 * Custom metrics — TS port of tests/eval/custom/test_positive.py.
 *
 * GEval (natural-language criterion), DAGMetric (decision tree of binary
 * checks) and ArenaGEval (pairwise comparison). Arena stays local-only, as
 * in Python: its name-masking judge step is irreducibly flaky, so CI is
 * not gated on it.
 */

import { describe, expect, it } from "vitest";
import {
  ArenaGEval,
  BinaryJudgementNode,
  DAGMetric,
  DeepAcyclicGraph,
  GEval,
  TaskNode,
} from "deepeval/metrics";
import {
  ArenaTestCase,
  Contestant,
  LLMTestCase,
  SingleTurnParams,
} from "deepeval/test-case";

import { backendAvailable, HAS_OPENAI_KEY, IS_LOCAL } from "../src/config.js";
import { judge, judged } from "../src/judge.js";
import { measureAndLog, why } from "../src/report.js";
import { answer, generateDirect } from "../src/sut.js";

const backendUp = HAS_OPENAI_KEY && (await backendAvailable());

// ---------------------------------------------------------------------------
// GEval — domain-specific criterion in natural language
// ---------------------------------------------------------------------------

describe.skipIf(!backendUp)("custom: GEval", () => {
  it("includes a disclaimer on tax advice", async () => {
    // When asked for tax figures, the assistant should remind that rates
    // can change and the user should verify with current sources.
    const question = "What's the ITP rate I'll pay buying a flat in Madrid?";
    const result = await answer(question, {
      useRag: true,
      maxTokens: 300,
      systemPrompt:
        "You are a Spanish real-estate assistant. When you quote " +
        "any tax rate or article number, always add a short " +
        "sentence reminding the user to verify the current rate " +
        "with the autonomous community before relying on it.",
    });
    const tc = new LLMTestCase({ input: question, actualOutput: result.text });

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
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// DAGMetric — decision tree of binary checks
// ---------------------------------------------------------------------------

/** One TaskNode → one BinaryJudgementNode → terminal verdicts. */
function proceduralDag(): DeepAcyclicGraph {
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

  return new DeepAcyclicGraph({ rootNodes: [root] });
}

describe.skipIf(!backendUp)("custom: DAG", () => {
  it("procedural buying-steps check", async () => {
    const question = "Walk me through the steps to buy a resale flat in Spain.";
    const result = await answer(question, { useRag: true, maxTokens: 500 });
    const tc = new LLMTestCase({ input: question, actualOutput: result.text });

    const m = new DAGMetric({
      name: "ProceduralAnswer",
      dag: proceduralDag(),
      threshold: 0.5,
      model: judge,
      showIndicator: false,
    });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

describe.skipIf(!backendUp || !IS_LOCAL)("custom: DAG layered (local)", () => {
  it("procedural → arras → NIE", async () => {
    // Three-level DAG. Each branch gets its OWN fail leaf — shared
    // VerdictNodes corrupt parent tracking (same constraint as Python).
    const question = "Walk me through the steps to buy a resale flat in Spain.";
    const result = await answer(question, { useRag: true, maxTokens: 500 });
    const tc = new LLMTestCase({ input: question, actualOutput: result.text });

    const mentionsNie = new BinaryJudgementNode({
      criteria: "Does the answer reference obtaining a NIE?",
    });
    mentionsNie.addVerdict(true, { score: 10 });
    mentionsNie.addVerdict(false, { score: 0 });

    const mentionsArras = new BinaryJudgementNode({
      criteria: "Does the answer mention the deposit contract (arras / contrato de arras)?",
    });
    mentionsArras.addVerdict(true, { then: mentionsNie });
    mentionsArras.addVerdict(false, { score: 0 });

    const looksProcedural = new BinaryJudgementNode({
      criteria: "Is the answer an ordered, numbered sequence of distinct steps?",
    });
    looksProcedural.addVerdict(true, { then: mentionsArras });
    looksProcedural.addVerdict(false, { score: 0 });

    const root = new TaskNode({
      instructions: "Read the assistant answer; downstream nodes judge it.",
      evaluationParams: [SingleTurnParams.ACTUAL_OUTPUT],
      outputLabel: "answer",
    });
    root.addNode(looksProcedural);

    const m = new DAGMetric({
      name: "BuyingProcessLayered",
      dag: new DeepAcyclicGraph({ rootNodes: [root] }),
      threshold: 0.5,
      model: judge,
      showIndicator: false,
    });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// ArenaGEval — pairwise comparison of two answers (local-only, flaky judge)
// ---------------------------------------------------------------------------

describe.skipIf(!HAS_OPENAI_KEY || !IS_LOCAL)("custom: ArenaGEval (local)", () => {
  it("prefers the concrete answer over the vague one", async () => {
    const question = "What rate of ITP applies in Andalucía and Madrid?";

    const [concrete, vague] = await Promise.all([
      generateDirect(
        "You are precise. Always quote exact figures and the legal source.",
        question,
      ),
      generateDirect(
        "You are vague. Avoid giving specific figures; speak in generalities.",
        question,
      ),
    ]);

    const tc = new ArenaTestCase({
      contestants: [
        // Short stable names — the judge must echo the name verbatim, and
        // expressive names occasionally get hallucinated variants.
        new Contestant({ name: "A", testCase: new LLMTestCase({ input: question, actualOutput: concrete }) }),
        new Contestant({ name: "B", testCase: new LLMTestCase({ input: question, actualOutput: vague }) }),
      ],
    });
    const m = new ArenaGEval({
      name: "MoreConcreteWins",
      evaluationParams: [SingleTurnParams.ACTUAL_OUTPUT],
      criteria:
        "Pick the contestant that provides more specific, verifiable " +
        "tax figures and clearer citations of the autonomous communities.",
      model: judge,
      showIndicator: false,
    });
    // ArenaGEval returns the winning contestant's name, not a score.
    const winner = await m.measure(tc);
    console.log(`\nArenaGEval winner = ${winner}  reason: ${m.reason}`);
    expect(winner, `expected concrete answer (A) to win: ${m.reason}`).toBe("A");
  });
});
