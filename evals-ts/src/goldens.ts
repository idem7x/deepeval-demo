/**
 * Golden Q&A dataset — reads the SAME `knowledge/synth/goldens.json` the
 * Python suite uses, so the two suites can never drift apart on data.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { REPO_ROOT } from "./config.js";

export interface Golden {
  id: string;
  input: string;
  expected_output: string;
  must_mention: string[];
  rag_filter: Record<string, string>;
  smoke: boolean;
}

const GOLDENS_PATH = resolve(REPO_ROOT, "knowledge", "synth", "goldens.json");

export function load(): Golden[] {
  return JSON.parse(readFileSync(GOLDENS_PATH, "utf-8")) as Golden[];
}

export function smokeOnly(): Golden[] {
  return load().filter((g) => g.smoke);
}
