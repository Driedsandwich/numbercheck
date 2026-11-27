// Compares the statuses (and match scores) produced inside the browser (test/browser_<dtype>.json) with Python MAIN.
//   node test/browser_compare.mjs
import fs from "node:fs"; import path from "node:path"; import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
const SRC = process.env.NC_SRC || path.join(here, "..", "..", "x324_b_numbercheck");
const py = new Map(fs.readFileSync(path.join(SRC, "eval", "predictions_pp.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => { const d = JSON.parse(l); return [d.id, d.MAIN]; }));
const load = (dt) => { const f = path.join(here, "browser_" + dt + ".json"); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : null; };
const R = { fp32: load("fp32"), q8: load("q8") };
for (const dt of ["fp32", "q8"]) {
  const r = R[dt]; if (!r) continue;
  const st = r.status ?? r; const ids = [...py.keys()]; const diff = ids.filter((i) => st[i] !== py.get(i));
  console.log(`browser (WASM) ${dt}: ${ids.length - diff.length} / ${ids.length} identical to Python MAIN; differing ids: ${diff.join(",") || "none"}`);
  if (r.score) {
    const near = diff.filter((i) => r.score[i] != null && Math.abs(r.score[i] - 0.38) < 0.02);
    console.log(`  of the ${diff.length} differences, ${near.length} have a browser match score within 0.02 of 0.38 (${diff.filter((i) => r.score[i] == null).length} have no score)`);
  }
}
if (R.fp32?.score && R.q8?.score) {   // how far q8 moves the match score of the top indicator (browser, same page)
  const d = Object.keys(R.q8.score).filter((i) => R.q8.score[i] != null && R.fp32.score[i] != null).map((i) => Math.abs(R.q8.score[i] - R.fp32.score[i])).sort((a, b) => a - b);
  console.log(`browser q8 vs browser fp32, |difference of the top match score| over ${d.length} claims: median ${d[d.length >> 1].toFixed(4)}, 95th pct ${d[Math.floor(d.length * 0.95)].toFixed(4)}, max ${d[d.length - 1].toFixed(4)}`);
  const sd = R.fp32.score; const diffs = Object.keys(R.q8.status).filter((i) => R.q8.status[i] !== py.get(i));
  console.log("  differing ids: browser q8 score vs fp32 score:", diffs.slice(0, 6).map((i) => `${i} ${R.q8.score[i]?.toFixed(3)}/${sd[i]?.toFixed(3)}`).join("; "));
}
