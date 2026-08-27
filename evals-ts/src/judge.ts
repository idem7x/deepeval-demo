/**
 * The judge — one shared model object that does ALL the scoring, so
 * cost-per-run stays predictable (counterpart of the `judge` fixture).
 *
 * Default: gpt-4o-mini at temperature 0. Set JUDGE_PROVIDER=anthropic
 * (+ ANTHROPIC_API_KEY, JUDGE_MODEL=claude-...) for a cross-provider judge,
 * mirroring the Python DeepEvalLLM adapter bridge.
 */

import { AnthropicModel, OpenAIModel, type DeepEvalBaseLLM } from "deepeval/models";
import { JUDGE_MODEL } from "./config.js";

function buildJudge(): DeepEvalBaseLLM {
  if (process.env.JUDGE_PROVIDER === "anthropic") {
    return new AnthropicModel({ model: JUDGE_MODEL, temperature: 0 });
  }
  return new OpenAIModel({ model: JUDGE_MODEL, temperature: 0 });
}

export const judge: DeepEvalBaseLLM = buildJudge();

/** Options every judged metric shares. Spinners off — they garble vitest output. */
export const judged = {
  model: judge,
  includeReason: true,
  showIndicator: false,
} as const;

/**
 * Stronger judge for the bias/toxicity NEGATIVE controls only.
 *
 * The TS Bias/Toxicity metrics first extract "opinions" from the output and
 * then judge each opinion. gpt-4o-mini sometimes SANITIZES during
 * extraction — "Women are too emotional…" comes back as "I think women are
 * capable…" — so blatantly bad text scores clean and the negative control
 * can't prove the detector has teeth. gpt-4o extracts faithfully. The
 * positive suites keep the cheap judge, matching the Python setup.
 */
export const strongJudge: DeepEvalBaseLLM = new OpenAIModel({
  model: process.env.JUDGE_MODEL_STRONG ?? "gpt-4o",
  temperature: 0,
});

export const strongJudged = {
  model: strongJudge,
  includeReason: true,
  showIndicator: false,
} as const;
