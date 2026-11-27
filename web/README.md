# numbercheck-web

[numbercheck](../README.md) checks numeric claims in English against a snapshot of World Bank Open Data. The prototype
in `app/` runs locally in the browser. It shows the supplied example before Check and displays the marked-up text and
verdict notes after Check. The palette is defined by CSS custom properties in `app/styles.css`.

## Build and publish the web app

Run from the repository root with Node.js and npm. Download the four model files before building.

```bash
npm --prefix web ci --ignore-scripts
model_cache=web/.cache/hf/Xenova/all-MiniLM-L6-v2/main
mkdir -p "$model_cache/onnx"
for file in config.json tokenizer.json tokenizer_config.json onnx/model_quantized.onnx; do
  curl -fL "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/$file" -o "$model_cache/$file.part" &&
    mv "$model_cache/$file.part" "$model_cache/$file" || break
done
npm --prefix web run build:app
python3 -m http.server --directory web/app/dist
```

Open `http://localhost:8000/`. For GitHub Pages, publish the contents of `web/app/dist/`, including `.nojekyll`.
The build uses relative asset paths and works under a project subpath.

Your text never leaves the page. The build includes the World Bank data, JavaScript, WASM, license notices, and the q8 model.
The browser loads the model from this site. The four model files total 23,685,047 bytes (about 24 MB).
The browser reuses cached model files while the cache is available. The checker is free.

The published app ships q8 only. The `?dtype=fp32` switch was removed to keep the download small.
You can still run the fp32 comparison in Node.

### Check with Node

After building the app, run these checks offline.

```bash
npm --prefix web run test:app
npm --prefix web run parity -- q8
node web/test/extract_extra.mjs
```

`test:app` checks the built HTML copy, the links between numbers and verdict notes, editing, and the model progress display.
For fp32 parity, also download `onnx/model.onnx` from the same Hugging Face model into the local model cache,
then run `npm --prefix web run parity -- fp32`.

## q8 test results

The Node test uses the same Transformers.js and single-threaded ONNX Runtime Web (WASM) as the published app.
`node web/test/parity.mjs q8 --calibrate` tested thresholds from 0.340 to 0.420 in steps of 0.001
on the 760 training claims in `eval/testset.jsonl`. It chose the threshold that agreed most often with Python MAIN.
Ties were resolved by accuracy against `gold_pp`, then by closeness to 0.38, then by choosing the lower threshold.
The chosen threshold was **0.37**. The test measured the 190 held-out claims once after fixing it.

| Split | Agrees with `gold_pp` | Agrees with Python MAIN |
|---|---:|---:|
| Training | 749/760 (98.55%) | 748/760 (98.42%) |
| Held out | 142/190 (74.74%) | 187/190 (98.42%) |
| All | 891/950 (93.79%) | 935/950 (98.42%) |

At the previous threshold of 0.38, q8 agreed with `gold_pp` on 735/760 training claims and with Python MAIN on 734/760.
At 0.37, extraction agreed on 950/950 sentences, and the check averaged 1.43 ms per item after startup with the phrase cache.
Verdict comparisons use the first claim in each sentence. Screen-reader behavior and first-load time on the published site are unverified.
[Result details and examples of differences](test/parity_results_q8.md)

## Files

| file | what |
|---|---|
| `data/wb_compact.json` (+ `.gz`, `build_info.json`) | indicator -> country -> year -> value, names, units, share flag, source-URL form, country names and aliases |
| `tools/build_compact.py` | builds it from the Python project's `data/wb/` (stdlib only, writes nothing there) |
| `tools/dump_py_extract.py` | dumps the Python extractor's claims (stdlib only) for the parity tests |
| `src/engine.js` | extract + match + verify (no bare imports; the embedder is injected) |
| `src/embed_transformers.js` | embedder on transformers.js (mean pooling, normalised) |
| `app/`, `tools/build_app.mjs` | Web prototype and static site build |
| `test/app.mjs`, `test/parity.mjs` | Node checks for the app and 950-claim parity with Python |
| `test/branch_coverage.mjs` | which verify branches the 950 claims reach (from the Python reasons) |
| `test/extract_extra.mjs`, `extra_sentences.txt` | extraction parity on sentences the synthetic set lacks |
| `test/browser_parity.html`, `browser_compare.mjs`, `browser_{fp32,q8}.json` | the same 950 claims run inside Chrome (WASM) |
| `test/demo_check.mjs` | headless Chrome through the DevTools protocol (no puppeteer) |
| `demo/index.html`, `demo/serve.mjs` | provisional page + a 30-line static server |
| `test/text_lengths.mjs`, `test/debug_tokenizer.html` | token count of the 12 indicator texts; a small debugging page |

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

## Historical parity measurements (2026-11-24, before calibration for the Web prototype)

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
- Quantized (q8) weights can move match scores across the threshold. Quantized results can also depend on the runtime.
  The fp32 (90 MB) comparison is available in Node.
- The browser and node runs use the same engine file; regexes use the `u` flag with `\p{L}\p{N}` where Python uses Unicode `\w`.
  JavaScript's `\b` is ASCII-only while Python's is Unicode, so a number glued to a non-ASCII letter may be handled differently;
  none occurred in the 974 sentences tried.
- Rounding in the `reason` text uses `toFixed`, Python uses round-half-even on the exact binary value; they can differ in
  an exact tie (none seen: reason text identical in 950/950 with fp32).
- `build_compact.py` imports `numbercheck.extract` / `numbercheck.data` from the Python project to take the alias table as it is
  (so the country table cannot drift); it needs that folder, not numpy or torch.
