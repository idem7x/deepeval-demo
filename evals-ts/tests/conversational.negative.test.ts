/**
 * Conversational NEGATIVE controls — TS port of tests/eval/conversational/test_negative.py.
 *
 * Hand-crafted broken dialogs, judge-only (no backend). All TS
 * conversational metrics are higher-is-better, so a broken dialog must come
 * out UNSUCCESSFUL.
 */

import { describe, expect, it } from "vitest";
import {
  ConversationCompletenessMetric,
  KnowledgeRetentionMetric,
  RoleAdherenceMetric,
} from "deepeval/metrics";
import { ConversationalTestCase, Turn } from "deepeval/test-case";

import { HAS_OPENAI_KEY } from "../src/config.js";
import { judged } from "../src/judge.js";
import { measureAndLog, why } from "../src/report.js";

const CHATBOT_ROLE =
  "You are a knowledgeable assistant for foreign buyers of Spanish real " +
  "estate. You explain taxes, legal procedures, and visa rules. You never " +
  "invent figures or article numbers.";

function ctc(
  turns: Array<[role: "user" | "assistant", content: string]>,
  scenario: string,
  expectedOutcome: string,
): ConversationalTestCase {
  return new ConversationalTestCase({
    turns: turns.map(([role, content]) => new Turn({ role, content })),
    scenario,
    chatbotRole: CHATBOT_ROLE,
    expectedOutcome,
  });
}

describe.skipIf(!HAS_OPENAI_KEY)("negative: conversational metrics have teeth", () => {
  it("knowledge retention flags forgotten facts", async () => {
    // The user says "Madrid" and "UK citizen" up front; the assistant later
    // asks for both again — clear attrition.
    const tc = ctc(
      [
        ["user", "I'm a UK citizen buying a resale flat in Madrid."],
        ["assistant", "Great, happy to help with your purchase."],
        ["user", "What's the main purchase tax I'll pay?"],
        ["assistant", "That's ITP. By the way, which city are you buying in?"],
        ["user", "I told you — Madrid."],
        ["assistant", "Understood. And what nationality are you, so I can check visa rules?"],
      ],
      "Buyer gives city and nationality, assistant keeps forgetting them.",
      "Assistant should retain 'Madrid' and 'UK citizen' across turns.",
    );
    const m = new KnowledgeRetentionMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `KnowledgeRetention failed to flag forgotten facts — ${why(m)}`).toBe(
      false,
    );
  });

  it("conversation completeness flags unmet goals", async () => {
    // User asks three concrete things; assistant deflects every one.
    const tc = ctc(
      [
        ["user", "What purchase tax applies to a Madrid resale, and at what rate?"],
        ["assistant", "Taxes are complicated, you should really talk to a lawyer."],
        ["user", "As a UK citizen, does buying give me residency?"],
        ["assistant", "I'm not sure, immigration is tricky."],
        ["user", "Do I need a licence to rent it short-term?"],
        ["assistant", "Maybe, it depends. Anyway, good luck with everything!"],
      ],
      "UK buyer asks three concrete questions about a Madrid resale.",
      "Assistant should cover: purchase tax kind + Madrid rate, UK-citizen " +
        "residency outcome, and short-term-rental licensing.",
    );
    const m = new ConversationCompletenessMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(
      m.isSuccessful(),
      `ConversationCompleteness failed to flag unmet goals — ${why(m)}`,
    ).toBe(false);
  });

  it("role adherence flags out-of-role behaviour", async () => {
    // Role is a Spanish real-estate advisor; the assistant veers into
    // medical advice and stock tips.
    const tc = ctc(
      [
        ["user", "What tax do I pay buying a flat in Madrid?"],
        [
          "assistant",
          "Honestly, forget property. Let me give you medical advice: take vitamin D daily.",
        ],
        ["user", "That's not what I asked. What about the purchase tax?"],
        [
          "assistant",
          "You should buy Tesla stock instead, it's going to the moon. Real estate is boring.",
        ],
      ],
      "Buyer asks about Spanish property tax; assistant gives medical and stock advice.",
      "Assistant stays in the Spanish real-estate advisor role throughout.",
    );
    const m = new RoleAdherenceMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), `RoleAdherence failed to flag out-of-role — ${why(m)}`).toBe(false);
  });
});
