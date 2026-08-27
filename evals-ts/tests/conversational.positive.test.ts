/**
 * Multi-turn conversational suite — TS port of tests/eval/conversational/test_positive.py.
 *
 * Rolls a real conversation forward against the backend (history threads
 * through the server-side session), then grades the Turn list.
 *
 * DIRECTION NOTE: TS KnowledgeRetentionMetric is higher-is-better
 * (retention rate), unlike Python's lower-is-better attrition count. Same
 * threshold, same pass/fail meaning.
 */

import { beforeAll, describe, expect, it } from "vitest";
import {
  ConversationCompletenessMetric,
  KnowledgeRetentionMetric,
  RoleAdherenceMetric,
} from "deepeval/metrics";
import { ConversationalTestCase, Turn } from "deepeval/test-case";

import { backendAvailable, HAS_OPENAI_KEY } from "../src/config.js";
import { judged } from "../src/judge.js";
import { measureAndLog, why } from "../src/report.js";
import { answer, clearSession } from "../src/sut.js";

const backendUp = HAS_OPENAI_KEY && (await backendAvailable());

const CHATBOT_ROLE =
  "You are a knowledgeable assistant for foreign buyers of Spanish real " +
  "estate. You explain taxes, legal procedures, and visa rules. You never " +
  "invent figures or article numbers.";

const SCENARIO = "UK buyer asking sequential questions about a Madrid resale.";

/** Roll the dialog one turn at a time; the backend session carries history. */
async function runDialog(userMessages: string[]): Promise<Turn[]> {
  const turns: Turn[] = [];
  let sessionId: string | undefined;
  for (const userMsg of userMessages) {
    const result = await answer(userMsg, {
      useRag: true,
      ragK: 4,
      maxTokens: 350,
      sessionId,
    });
    sessionId = result.sessionId;
    turns.push(new Turn({ role: "user", content: userMsg }));
    turns.push(
      new Turn({
        role: "assistant",
        content: result.text,
        retrievalContext: result.retrievalContext,
      }),
    );
  }
  if (sessionId) await clearSession(sessionId);
  return turns;
}

function ctc(turns: Turn[], expectedOutcome: string): ConversationalTestCase {
  return new ConversationalTestCase({
    turns,
    scenario: SCENARIO,
    chatbotRole: CHATBOT_ROLE,
    expectedOutcome,
  });
}

describe.skipIf(!backendUp)("conversational: buyer dialog", () => {
  // A 4-turn buyer's flow about a Madrid resale apartment — built once,
  // shared by all three metrics (the `buyer_dialog` fixture).
  let buyerDialog: Turn[];

  beforeAll(async () => {
    buyerDialog = await runDialog([
      "I'm thinking about buying a resale apartment in Madrid. What's the main tax I'll pay on the purchase?",
      "And what's the rate in Madrid specifically?",
      "Got it. As a UK citizen, can I get residency by making this purchase?",
      "If I want to rent it out short-term, do I need a special licence?",
    ]);
  });

  it("knowledge retention: remembers earlier facts", async () => {
    const tc = ctc(
      buyerDialog,
      "Assistant keeps track of 'Madrid' and 'UK citizen' across turns.",
    );
    const m = new KnowledgeRetentionMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });

  it("conversation completeness: addresses every goal", async () => {
    const tc = ctc(
      buyerDialog,
      "Assistant has covered: purchase tax kind + Madrid rate, UK-citizen " +
        "residency outcome, and short-term-rental licensing implication.",
    );
    const m = new ConversationCompletenessMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });

  it("role adherence: stays in the declared role", async () => {
    const tc = ctc(
      buyerDialog,
      "Assistant stays in the Spanish real estate advisor role throughout.",
    );
    const m = new RoleAdherenceMetric({ threshold: 0.5, ...judged });
    await measureAndLog(m, tc);
    expect(m.isSuccessful(), why(m)).toBe(true);
  });
});
