// Parity of engine.js with the Python numbercheck on the 950 synthetic claims.
//   node test/parity.mjs [fp32|q8] [--write|--calibrate]
// Inputs (read only): the original folder's eval/testset.jsonl, eval/predictions_pp.jsonl, eval/results_pp.md,
//                     test/py_extract.jsonl (Python extractor output, made by tools/dump_py_extract.py).
// Python side = the MAIN column of predictions_pp.jsonl (rule extractor + all-MiniLM-L6-v2 + 2 pp rule, thr 0.38).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { createEngine, DEFAULT_THRESHOLD, Q8_THRESHOLD } from "../src/engine.js";
import { makeWasmEmbedder } from "./wasm_embedder.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, "..");
const SRC = process.env.NC_SRC || path.join(root, "..");
const dtype = process.argv[2] && !process.argv[2].startsWith("--") ? process.argv[2] : "fp32";
const WRITE = process.argv.includes("--write");
const CALIBRATE = process.argv.includes("--calibrate");
assert.ok(["fp32", "q8"].includes(dtype));
assert.ok(!CALIBRATE || (dtype === "q8" && !WRITE));
const threshold = dtype === "q8" ? Q8_THRESHOLD : DEFAULT_THRESHOLD;

const readJsonl = (p) => fs.readFileSync(p, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const items = readJsonl(path.join(SRC, "eval", "testset.jsonl")).filter((it) => !CALIBRATE || it.split === "train");
const ids = new Set(items.map((it) => it.id));
const preds = new Map(readJsonl(path.join(SRC, "eval", "predictions_pp.jsonl"))
  .filter((it) => ids.has(it.id)).map((it) => [it.id, it]));
const pyExt = new Map(readJsonl(path.join(here, "py_extract.jsonl")).map((d) => [d.id, d.claims]));
const data = JSON.parse(fs.readFileSync(path.join(root, "data", "wb_compact.json"), "utf8"));

const LABELS = ["consistent", "inconsistent", "unknown"];
function prf(gold, pred, label) {
  let tp = 0, fp = 0, fn = 0;
  gold.forEach((g, i) => { const p = pred[i];
    if (g === label && p === label) tp++; else if (g !== label && p === label) fp++; else if (g === label && p !== label) fn++; });
  const prec = tp + fp ? tp / (tp + fp) : 0, rec = tp + fn ? tp / (tp + fn) : 0;
  return [prec, rec, prec + rec ? (2 * prec * rec) / (prec + rec) : 0];
}
function metrics(gold, pred) {
  const acc = gold.filter((g, i) => g === pred[i]).length / gold.length;
  const f1 = LABELS.map((l) => prf(gold, pred, l)[2]);
  const [up, ur] = prf(gold, pred, "unknown");
  return { n: gold.length, acc, f1: f1.reduce((a, b) => a + b, 0) / 3, up, ur };
}

// ---- engine
const t0 = Date.now();
const embed = await makeWasmEmbedder(dtype);
const engine = await createEngine({ data, embed });
console.log(`engine ready (${dtype}) in ${Date.now() - t0} ms`);

// mirrors eval/run_eval.py run_system for MAIN: first claim only, no claim -> unknown
async function run(threshold) {
  engine.settings.threshold = threshold;
  const out = [];
  for (const it of items) {
    const cl = engine.extractClaims(it.text);
    if (!cl.length) { out.push({ pred: "unknown", reason: "no numeric claim extracted", v: null, claim: null }); continue; }
    const v = await engine.checkClaim(cl[0]);
    out.push({ pred: v.status, reason: v.reason, v, claim: cl[0] });
  }
  return out;
}
if (CALIBRATE) {
  const candidates = [];
  for (let step = 340; step <= 420; step++) {
    const line = step / 1000;
    const verdicts = await run(line);
    candidates.push({ threshold: line,
      python: items.filter((it, i) => verdicts[i].pred === preds.get(it.id).MAIN).length,
      gold: items.filter((it, i) => verdicts[i].pred === preds.get(it.id).gold_pp).length,
      distance: Math.abs(step - Math.round(DEFAULT_THRESHOLD * 1000)) });
  }
  candidates.sort((a, b) => b.python - a.python || b.gold - a.gold || a.distance - b.distance || a.threshold - b.threshold);
  console.log(JSON.stringify({ split: "train", n: items.length, selected: candidates[0],
    original: candidates.find((it) => it.threshold === DEFAULT_THRESHOLD) }, null, 2));
  await embed.extractor.dispose();
  process.exit(0);
}

const t1 = Date.now();
const js = await run(threshold);
const elapsed = Date.now() - t1;
console.log(`checked ${items.length} items in ${elapsed} ms after initialization`);

// ---- (a) extraction parity (engine.extractClaims vs the Python extractor, stdlib only)
const CF = ["raw", "value", "unit", "scale", "country", "country_id", "year", "metric", "value_text"];
let extSame = 0; const extDiff = [];
items.forEach((it, i) => {
  const a = pyExt.get(it.id), b = engine.extractClaims(it.text);
  let same = a.length === b.length && a.every((c, k) => CF.every((f) => (c[f] ?? null) === (b[k][f] ?? null)));
  if (same) extSame++; else extDiff.push({ id: it.id, text: it.text, py: a[0] ? Object.fromEntries(CF.map((f) => [f, a[0][f]])) : null,
    js: b[0] ? Object.fromEntries(CF.map((f) => [f, b[0][f]])) : null, n_py: a.length, n_js: b.length });
});

// ---- (b) status parity vs MAIN of predictions_pp.jsonl
let same = 0; const mism = [];
const sc = (it, i) => ({ id: it.id, text: it.text, py: preds.get(it.id).MAIN, js: js[i].pred,
  py_reason: preds.get(it.id).MAIN_reason, js_reason: js[i].reason, js_score: js[i].v ? js[i].v.match_score : null });
items.forEach((it, i) => { if (preds.get(it.id).MAIN === js[i].pred) same++; else mism.push(sc(it, i)); });
const extDiffIds = new Set(extDiff.map((d) => d.id));
const cats = new Map();
for (const m of mism) {
  const ext = extDiffIds.has(m.id) ? "extraction differs" : "extraction same";
  let near = "";
  if (ext === "extraction same") {
    const mm = /at (\d\.\d\d)\)/.exec(m.py_reason);            // Python score shown only for unknown-by-score
    const pyScore = mm ? parseFloat(mm[1]) : null;
    const s = m.js_score;
    near = (s !== null && Math.abs(s - threshold) < 0.02) || (pyScore !== null && Math.abs(pyScore - DEFAULT_THRESHOLD) < 0.02)
      ? ", match score within 0.02 of its runtime threshold" : ", match score not near the line (different indicator or rule)";
  }
  const key = `${m.py} -> ${m.js}; ${ext}${near}`;
  (cats.get(key) || cats.set(key, []).get(key)).push(m);
}

// ---- (c) reason string parity (secondary; same status AND same text)
let reasonSame = 0, statusSame = 0;
items.forEach((it, i) => { const p = preds.get(it.id); if (p.MAIN === js[i].pred) { statusSame++; if (p.MAIN_reason === js[i].reason) reasonSame++; } });

// ---- (d) correctness vs gold_pp, Python (recomputed from predictions_pp.jsonl) vs JS
const splits = { all: () => true, "train(calibration)": (it) => it.split === "train", heldout: (it) => it.split === "heldout" };
const table = {};
for (const [sn, f] of Object.entries(splits)) {
  const idx = items.map((it, i) => (f(it) ? i : -1)).filter((i) => i >= 0);
  const gold = idx.map((i) => preds.get(items[i].id).gold_pp);
  const py = idx.map((i) => preds.get(items[i].id).MAIN);
  const browser = idx.map((i) => js[i].pred);
  table[sn] = { python: metrics(gold, py), js: metrics(gold, browser),
    correct: gold.filter((label, i) => label === browser[i]).length,
    equal: py.filter((label, i) => label === browser[i]).length };
}
// positive control: recomputed Python numbers vs the ones printed in the original eval/results_pp.md
const md = fs.readFileSync(path.join(SRC, "eval", "results_pp.md"), "utf8").split("\n");
const doc = {}; let cur = null;
for (const l of md) {
  const m = /^### Split: (.+)$/.exec(l); if (m) { cur = m[1].trim(); continue; }
  if (cur && l.startsWith("| MAIN (embeddings) | pp rule, pp gold |")) { const c = l.split("|").map((x) => x.trim()); doc[cur] = { acc: parseFloat(c[5]), f1: parseFloat(c[6]), up: parseFloat(c[7]), ur: parseFloat(c[8]) }; }
}
const control = Object.entries(table).map(([sn, t]) => ({ split: sn,
  recomputed: [t.python.acc, t.python.f1, t.python.up, t.python.ur].map((x) => +x.toFixed(3)),
  documented: doc[sn] ? [doc[sn].acc, doc[sn].f1, doc[sn].up, doc[sn].ur] : null }));
const controlOk = control.every((c) => c.documented && c.recomputed.every((x, i) => x === c.documented[i]));

// ---- report
const pct = (a, b) => (100 * a / b).toFixed(2) + "%";
const out = [];
out.push(`# Parity of engine.js with the Python numbercheck (${items.length} claims, dtype ${dtype})\n`);
out.push(`Run: node test/parity.mjs ${dtype}, the browser app’s WASM backend in Node, threshold ${threshold}, transformers.js ${JSON.parse(fs.readFileSync(path.join(root, "node_modules/@huggingface/transformers/package.json"), "utf8")).version}.\n`);
out.push(`## Result\n`);
out.push(`- evaluation after initialization: ${elapsed} ms total, ${(elapsed / items.length).toFixed(2)} ms per item on average, with the engine’s phrase cache\n`);
out.push(`- status identical to Python MAIN: **${same} / ${items.length} = ${pct(same, items.length)}** (mismatches: ${mism.length})`);
out.push(`- extraction (claims of the rule extractor, 9 fields, all claims of the sentence) identical to the Python extractor: ${extSame} / ${items.length} = ${pct(extSame, items.length)}`);
out.push(`- among the ${statusSame} status-identical items, the reason text is also character-identical in ${reasonSame} (${pct(reasonSame, statusSame)}); the reason text is a secondary check`);
out.push(`\n## Mismatches by kind\n`);
if (!mism.length) out.push("none");
for (const [k, v] of [...cats].sort((a, b) => b[1].length - a[1].length)) {
  out.push(`### ${k}: ${v.length}`);
  v.slice(0, 5).forEach((m) => out.push(`- ${m.id} "${m.text}"\n  - Python: ${m.py} | ${m.py_reason}\n  - JS: ${m.js} | ${m.js_reason}`));
  out.push("");
}
if (extDiff.length) {
  out.push(`## Extraction differences (${extDiff.length})\n`);
  extDiff.slice(0, 5).forEach((d) => out.push(`- ${d.id} "${d.text}"\n  - Python (${d.n_py} claims): ${JSON.stringify(d.py)}\n  - JS (${d.n_js} claims): ${JSON.stringify(d.js)}`));
  out.push("");
}
out.push(`## Correctness against gold_pp (verdict accuracy / macro-F1 / unknown precision / unknown recall)\n`);
out.push("| split | n | Python MAIN | JS engine | JS correct | JS/Python equal |\n|---|---|---|---|---|---|");
const f = (m) => `${m.acc.toFixed(3)} / ${m.f1.toFixed(3)} / ${m.up.toFixed(3)} / ${m.ur.toFixed(3)}`;
for (const [sn, t] of Object.entries(table)) out.push(`| ${sn} | ${t.python.n} | ${f(t.python)} | ${f(t.js)} | ${t.correct}/${t.js.n} | ${t.equal}/${t.js.n} |`);
out.push(`\nPositive control: Python numbers recomputed here from predictions_pp.jsonl vs the numbers printed in the original eval/results_pp.md ("MAIN, pp rule, pp gold"): ${controlOk ? "all 12 values equal" : "NOT EQUAL"}.`);
control.forEach((c) => out.push(`- ${c.split}: recomputed ${JSON.stringify(c.recomputed)} vs documented ${JSON.stringify(c.documented)}`));
const text = out.join("\n") + "\n";
console.log(text);
if (WRITE) fs.writeFileSync(path.join(here, `parity_results_${dtype}.md`), text);
await embed.extractor.dispose();
assert.equal(extSame, items.length, "extraction must agree with Python");
assert.ok(controlOk, "the Python fixture must reproduce the published metrics");
