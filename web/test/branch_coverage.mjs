// Which verify branches do the 950 claims reach?  Groups the Python MAIN_reason by its leading pattern (no model needed).
// The counts must add up to 950 (control).   node test/branch_coverage.mjs
import fs from "node:fs"; import path from "node:path"; import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = process.env.NC_SRC || path.join(here, "..", "..", "x324_b_numbercheck");
const rows = fs.readFileSync(path.join(SRC, "eval", "predictions_pp.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const B = [
  ["no claim extracted", /^no numeric claim extracted/],
  ["no country in the claim", /^no country found/],
  ["country not in snapshot", /^country '.*' is not in the statistics snapshot/],
  ["no metric phrase", /^no metric phrase/],
  ["below confidence threshold", /could not be matched to an indicator with enough confidence/],
  ["best indicator does not fit the unit", /does not fit the claim's unit/],
  ["no data (latest-year path)", /^no data for this country and indicator/],
  ["no value for that year", /^no value for .* in \d+ for /],
  ["pp verdict, year given", /^Claimed [^ ]+% vs official [^ ]+% \(\d+\): difference/],
  ["pp verdict, no year (latest year)", /^No year in the claim; used the latest available year \(\d+\)\. Claimed [^ ]+% vs/],
  ["relative verdict, year given", /^Claimed [^ ]+ vs official [^ ]+ \(\d+\): relative difference/],
  ["relative verdict, no year (latest year)", /^No year in the claim; used the latest available year \(\d+\)\. Claimed [^ ]+ vs official/],
  ["official value 0 (n/a)", /n\/a \(official value is 0\)/],
];
const cnt = new Map(B.map(([n]) => [n, 0])); let other = 0; const otherEx = [];
for (const r of rows) {
  const hit = B.find(([, re]) => re.test(r.MAIN_reason));
  if (hit && !(hit[0].startsWith("relative verdict") && /% vs official [^ ]+% \(/.test(r.MAIN_reason))) cnt.set(hit[0], cnt.get(hit[0]) + 1);
  else { other++; if (otherEx.length < 3) otherEx.push(r.MAIN_reason); }
}
let sum = other; for (const [n, c] of cnt) { console.log(String(c).padStart(4), n); sum += c; }
console.log(String(other).padStart(4), "other", otherEx);
console.log("sum", sum, "of", rows.length);
