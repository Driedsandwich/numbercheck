# numbercheck-web

The core of [numbercheck](../x324_b_numbercheck) as plain ES modules that run **in the browser (or node) only**: no server,
no LLM, no API key. Your text is never sent anywhere. The only network traffic is the one-time download of the embedding
model (`Xenova/all-MiniLM-L6-v2`, via transformers.js), and you can serve that file yourself.

It checks numeric claims in English text ("In 2020, life expectancy in Japan was 84.6 years.") against a World Bank snapshot
(12 indicators, 266 entities, 2000-2023) and answers consistent / inconsistent / unknown with the official value, year and
the indicator's URL. This folder holds the engine and a provisional test page only; the real screen is decided separately.

## Run

```bash
npm install                         # transformers.js (onnxruntime inside); needs network once
python3 -I tools/build_compact.py   # only to rebuild data/wb_compact.json from ../x324_b_numbercheck (read only)
node test/parity.mjs fp32           # 950 claims vs Python; add --write to write test/parity_results_fp32.md
node test/parity.mjs q8
node test/extract_extra.mjs         # extraction on 24 hand-written sentences vs Python
node demo/serve.mjs 8931 &          # then open http://127.0.0.1:8931/demo/index.html
node test/demo_check.mjs q8         # headless Chrome opens the demo and waits for a verdict (see "Demo")
```
`?dtype=fp32|q8` (default q8), `?auto=1#q=<sentence>` (test hook: run at once; the sentence is in the #fragment, which the browser never sends to a server, so do not put it in the query string), `?local=1` (take the model from `/models/`, i.e. `.cache/hf`,
instead of huggingface.co). The page needs http(s) (import map and fetch); it does not work from `file://`.

## Files

| file | what |
|---|---|
| `data/wb_compact.json` (+ `.gz`, `build_info.json`) | indicator -> country -> year -> value, names, units, share flag, source-URL form, country names and aliases |
| `tools/build_compact.py` | builds it from the Python project's `data/wb/` (stdlib only, writes nothing there) |
| `tools/dump_py_extract.py` | dumps the Python extractor's claims (stdlib only) for the parity tests |
| `src/engine.js` | extract + match + verify (no bare imports; the embedder is injected) |
| `src/embed_transformers.js` | embedder on transformers.js (mean pooling, normalised) |
| `test/parity.mjs`, `test/parity_results*.md` | 950-claim parity with Python (`parity_results_{fp32,q8}.md` are written by `parity.mjs --write`; `parity_results.md` is those two put together with `cat` plus a header) |
| `test/branch_coverage.mjs` | which verify branches the 950 claims reach (from the Python reasons) |
| `test/extract_extra.mjs`, `extra_sentences.txt` | extraction parity on sentences the synthetic set lacks |
| `test/browser_parity.html`, `browser_compare.mjs`, `browser_{fp32,q8}.json` | the same 950 claims run inside Chrome (WASM) |
| `test/demo_check.mjs` | headless Chrome through the DevTools protocol (no puppeteer) |
| `demo/index.html`, `demo/serve.mjs` | provisional page + a 30-line static server |
| `test/token_lengths.mjs`, `test/debug_tokenizer.html` | token count of the 12 indicator texts; a small debugging page |

## API

```js
import { createEngine } from "./src/engine.js";
import { makeEmbedder } from "./src/embed_transformers.js";
import * as T from "@huggingface/transformers";          // or an import map to dist/transformers.min.js
const data = await (await fetch("data/wb_compact.json")).json();
const engine = await createEngine({ data, embed: await makeEmbedder(T, { dtype: "fp32" }) });
const verdicts = await engine.checkText("In 2020, life expectancy in Japan was 84.6 years.");
```
A verdict has the Python names: `status` (consistent|inconsistent|unknown), `claim`, `official_value`, `official_year`,
`indicator_id`, `indicator_name`, `definition`, `relative_difference`, `reason`, `source_url`, `match_score`, `country`,
`threshold_kind` (pp|relative), `threshold_value`, `difference_pp`. Rules are the Python ones: match confidence >= 0.38
(`engine.settings.threshold`), share (%) indicators within 2 pp, other indicators within 5 % relative, no year in the claim =
latest year, unknown when country / indicator / value cannot be found. `embed` is any `async (texts) => unit vectors`.

## Sizes (measured)

| thing | bytes | gzip |
|---|---|---|
| `data/wb_compact.json` | 877,314 | 382,086 (the source snapshot `data/wb/*.json` is 17,757,136) |
| `src/engine.js` | 17,824 | 6,321 |
| transformers.js (`transformers.min.js`, includes the onnx JS) | 587,917 | 170,660 |
| onnx runtime wasm (`ort-wasm-simd-threaded.asyncify.wasm`) + `.mjs` | 26,861,777 + 53,057 | 6,596,823 + 19,321 |
| model `onnx/model_quantized.onnx` (q8) | 22,972,370 | 16,212,826 |
| model `onnx/model.onnx` (fp32) | 90,387,606 | not measured |
| `tokenizer.json` + `tokenizer_config.json` + `config.json` | 711,661 + 366 + 650 | 206,019 for tokenizer.json |

The model is the large part. The wasm file is also large; after the first visit the browser caches the model (transformers.js
uses the Cache API).

## Agreement with the Python version (measured 2026-11-24, 950 synthetic claims, `eval/testset.jsonl`)

Python side = column MAIN of `eval/predictions_pp.jsonl` (first extracted claim, threshold 0.38, 2 pp rule). Details and
examples: `test/parity_results.md`.

| where it ran | model file | status identical | note |
|---|---|---|---|
| node (onnxruntime-node) | fp32 | **950 / 950 (100 %)** | extraction identical 950/950, reason text identical 950/950 |
| node | q8 | 946 / 950 (99.58 %) | all 4 are `unknown` in Python and `inconsistent` here; match score 0.37-0.38 against the 0.38 line |
| Chrome headless (onnxruntime-web, WASM) | fp32 | **950 / 950 (100 %)** | `test/browser_compare.mjs` |
| Chrome headless (WASM) | q8 | 922 / 950 (97.05 %) | 28 differences (10 consistent->unknown, 6 inconsistent->unknown, 5 unknown->consistent, 7 unknown->inconsistent); in all 28 the browser q8 match score is within 0.02 of 0.38 (measured). Browser q8 vs browser fp32 top match score: median difference 0.0072, 95th percentile 0.0285, max 0.0492 over 905 claims |

Correctness against the pp gold (`gold_pp`; accuracy / macro-F1 / unknown precision / unknown recall), same as Python for fp32:
all 950: 0.926 / 0.926 / 0.802 / 1.000; train 760: 0.975 / 0.975 / 0.925 / 1.000; held-out 190: 0.732 / 0.738 / 0.490 / 1.000.
With node q8: 0.926 (all), 0.972 (train), 0.742 (held-out). With browser q8, accuracy on all 950 is 0.918 (not computed for the other splits).

Checks that the comparison could have failed: the Python numbers recomputed from the predictions file equal the numbers printed
in the original `results_pp.md` (12 values); moving the JS threshold to 0.34 / 0.36 / 0.40 / 0.42 gives 44 / 25 / 2 / 20 differing
statuses (fp32); the extractor was also compared with the Python extractor itself (stdlib, no model) on all 950 items and on 24
hand-written sentences with Côte d'Ivoire, Türkiye, Curaçao, "U.S.", several numbers per sentence, "per 1,000", "bn", "mn": all identical.

**Which branches the 950 claims reach** (`test/branch_coverage.mjs`, grouped by the Python reason text; the counts add up to 950): country not in snapshot 45; below confidence threshold 185; unit does not fit 14; no value for that year 109; pp verdict with year 274, without year 32; relative verdict with year 269, without year 22. **Branches with 0 claims, so ported but not compared with Python:** no numeric claim extracted, no country, no metric phrase, no data for the latest-year path, official value 0 (and the engine's multi-claim output beyond the first claim; extraction of all claims is compared, verdicts of claims after the first are not).

**Reading these numbers.** The test set is synthetic and templated, and Python and JS share the same rules, so 100 % agreement
shows that the port is faithful, not that the checker is right: held-out unknown precision is 0.49 (it says "unknown" for many
answerable claims), exactly as in the Python version. The thresholds were calibrated on the Python fp32 model.

## Demo (provisional page)

`demo/index.html` shows a text box and a Check button, says in Japanese and English that the page does not send the text out,
and prints status, official value, indicator and the source link (the URL is stored as a full URL per indicator in the JSON) (text is written with `textContent`, never as HTML).
All files come from this site (the import map points to the local `transformers.min.js`, and `wasmPaths` is set to the local
copy of the onnx wasm; the CDN default inside transformers.js is overridden), except the model, which comes from huggingface.co
unless `?local=1`.

Checked on 2026-11-24 with system Chrome headless (one process, DevTools protocol, `test/demo_check.mjs`):
1. `?local=1`, fresh browser profile, all hosts except 127.0.0.1 blocked in the browser, the Check button pressed through the DevTools protocol (also run with `auto=1`): page loads, the onnx file is requested from `/models/` (seen in the request log), verdict for
   "In 2020, life expectancy in Japan was 84.6 years." = consistent (SP.DYN.LE00.IN, official 84.56, 2020). No request to another host.
2. Without `?local=1`, fresh browser profile, only huggingface.co / hf.co reachable: model downloaded from Hugging Face
   (about 4 s here) and the same verdict. Requests went to `huggingface.co` and `us.aws.cdn.hf.co`.
The sentence is not in any request URL (logged). Not done: a screenshot, other browsers (Safari, Firefox), a phone, WebGPU, multi-threaded wasm (set to 1 thread so that no
cross-origin isolation is needed).

## Limits

- English text only; numbers are found by regular expressions (`$2.1 trillion`, `65%`, `72.5 years`, `per 1,000`). The engine returns every claim of a text; the parity test uses the first claim of each sentence, like the Python evaluation. It does not read relations ("grew by 5 %", "more than Germany"). The LLM parser
  (`llm_parse`, `check_parsed`), the TSVer store (`series.py`), the TF-IDF matcher, the CLI and the MCP server are not ported.
- 12 indicators, years 2000-2023 in the snapshot (World Bank API, `lastupdated` 2026-11-11 in the snapshot, CC BY 4.0, not
  endorsed by the World Bank). A claim outside that is "unknown".
- Quantized (q8) weights move some match scores across the 0.38 line (see the table); use fp32 (90 MB) if exact agreement with Python
  matters. In the browser, WASM q8 differs from node q8 (28 vs 4 differences), so q8 results depend on the runtime.
- The browser and node runs use the same engine file; regexes use the `u` flag with `\p{L}\p{N}` where Python uses Unicode `\w`.
  JavaScript's `\b` is ASCII-only while Python's is Unicode, so a number glued to a non-ASCII letter may be handled differently;
  none occurred in the 974 sentences tried.
- Rounding in the `reason` text uses `toFixed`, Python uses round-half-even on the exact binary value; they can differ in
  an exact tie (none seen: reason text identical in 950/950 with fp32).
- The demo defaults to q8 (23 MB) because fp32 is 90 MB; in the browser q8 reproduced the Python status in 922/950 and fp32 in 950/950 (see the table). The default is a choice for the owner to make; `?dtype=fp32` selects the exact one.
- Leftover files that could not be deleted here: `demo/dump_q8.html`, `demo/dump_q8.err` (a failed first attempt with `--dump-dom`), `demo/serve.log`, `test/debug_tokenizer.html`, the Chrome profiles in `.cache/`.
- `build_compact.py` imports `numbercheck.extract` / `numbercheck.data` from the Python project to take the alias table as it is
  (so the country table cannot drift); it needs that folder, not numpy or torch.
