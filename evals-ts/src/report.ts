/**
 * Metric result logging — the counterpart of the measure()-wrapping autouse
 * fixture in tests/eval/conftest.py. TS metrics are called explicitly, so
 * instead of monkey-patching we just funnel every measure through here.
 */

import type { BaseMetric, BaseConversationalMetric } from "deepeval/metrics";

type AnyMetric = BaseMetric | BaseConversationalMetric;

function shorten(s: string | undefined, limit = 500): string | undefined {
  if (s == null) return undefined;
  const t = String(s).trim();
  return t.length <= limit ? t : `${t.slice(0, limit).trimEnd()} …`;
}

/** Run `measure` and print a one-look summary (score, threshold, verdict, reason). */
export async function measureAndLog(metric: AnyMetric, testCase: unknown): Promise<void> {
  await (metric as { measure(tc: unknown): Promise<unknown> }).measure(testCase);
  const success = metric.isSuccessful();
  const verdict = success === undefined ? "?" : success ? "PASS" : "FAIL";
  const score = typeof metric.score === "number" ? metric.score.toFixed(3) : String(metric.score);
  const thr = metric.threshold !== null ? ` (thr ${metric.threshold})` : "";
  console.log(`\n[${verdict}] ${metric.name} score=${score}${thr}`);
  if (metric.reason) console.log(`   reason: ${shorten(metric.reason, 800)}`);
}

/** Assertion message with score + judge reason, like the Python f-strings. */
export function why(metric: AnyMetric): string {
  const score = typeof metric.score === "number" ? metric.score.toFixed(2) : String(metric.score);
  return `${metric.name} ${score}: ${metric.reason ?? "(no reason)"}`;
}
