// Extraction-only parity on hand-written sentences that the synthetic set does not cover (non-ASCII names, several
// numbers per sentence, scales, "per 1,000", abbreviations).  No model needed.   node test/extract_extra.mjs
import fs from "node:fs"; import path from "node:path"; import { fileURLToPath } from "node:url";
import { createEngine } from "../src/engine.js";
const here = path.dirname(fileURLToPath(import.meta.url));
const data = JSON.parse(fs.readFileSync(path.join(here, "..", "data", "wb_compact.json"), "utf8"));
const embed = async (texts) => texts.map(() => [0]);                 // dummy: extraction does not use it
const engine = await createEngine({ data, embed });
const py = fs.readFileSync(path.join(here, "py_extract_extra.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const CF = ["raw", "value", "unit", "scale", "country", "country_id", "year", "metric", "value_text"];
let same = 0, nclaims = 0; const diffs = [];
for (const d of py) {
  const b = engine.extractClaims(d.text); nclaims += d.claims.length;
  const ok = b.length === d.claims.length && d.claims.every((c, k) => CF.every((f) => (c[f] ?? null) === (b[k][f] ?? null)));
  if (ok) same++; else diffs.push({ text: d.text, py: d.claims.map((c) => CF.map((f) => c[f]).join("|")), js: b.map((c) => CF.map((f) => c[f]).join("|")) });
}
console.log(`sentences ${py.length}, Python claims ${nclaims}, identical sentences ${same}/${py.length}`);
diffs.forEach((x) => console.log(JSON.stringify(x, null, 1)));
