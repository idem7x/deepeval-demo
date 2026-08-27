/**
 * Workaround for a packaging bug in deepeval@0.9.x (npm): the published dist
 * contains a STALE `dist/telemetry.js` (an old Sentry-based module) next to
 * the real `dist/telemetry/` directory. Node's CJS resolution prefers the
 * file, so every `require("../telemetry")` inside the package loads the
 * stale module — which is missing `inComponentScope` (crashing every
 * `metric.measure()`) and requires `@sentry/node` (not even a declared
 * dependency). Removing the stale file+types lets resolution fall through
 * to `dist/telemetry/index.js`, which is what the code was compiled against.
 *
 * Runs on postinstall. Delete this once upstream ships a fixed package
 * (check: does `require("deepeval/dist/... telemetry")` still shadow?).
 */

import { rmSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const dist = resolve(here, "..", "node_modules", "deepeval", "dist");

let patched = false;
for (const stale of ["telemetry.js", "telemetry.d.ts"]) {
  const p = resolve(dist, stale);
  if (existsSync(p)) {
    rmSync(p);
    patched = true;
  }
}
if (patched) {
  console.log("[patch-deepeval] removed stale dist/telemetry.{js,d.ts} (shadowed dist/telemetry/)");
}
