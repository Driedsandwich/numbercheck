# numbercheck

Check a number in English text against World Bank Open Data and see the evidence beside the claim. numbercheck finds numeric claims, matches them to indicators, and shows the recorded value, year, and source when available. Try it in your browser, use the Python CLI for JSON output, or connect the local MCP server to an AI agent.

## Try it

**Public demo URL** · TBD

Paste an English sentence and select **Check**. Try “In 2020, life expectancy in Japan was 84.6 years.” Select a highlighted number to jump to its note, then inspect the indicator, year, and source. The static app runs the check in your browser and keeps the text on the page.

- **Match** (`consistent`) means the claimed value falls within the comparison tolerance.
- **Mismatch** (`inconsistent`) means it falls outside that tolerance.
- **Unknown** (`unknown`) means the checker could not establish a usable comparison. Read the reason before drawing a conclusion.

## Run locally

### Browser

Use Node.js, npm, and Python. Install the web dependencies and put the Xenova model files in the local cache using the paths in the [web build instructions](web/README.md#build-and-publish-the-web-app). Initial setup requires access to the packages and model files. Once those are in place, build and serve the static app from the repository root.

```bash
npm --prefix web run build:app
python3 -m http.server --bind 127.0.0.1 --directory web/app/dist
```

Open `http://127.0.0.1:8000/`. The build serves the snapshot, quantized model, and runtime from the same site. For browser integrations, the app's **For AI agents** page explains `await window.numbercheck.check(text)`.

### Python CLI

From the repository root, use Python 3.10 or later and install in editable mode so the code can read the bundled snapshot from the checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
numbercheck find "life expectancy" --method tfidf
numbercheck check "In 2020, life expectancy in Japan was 84.6 years."
```

`find` returns a JSON list of candidate indicators with scores and definitions. Use `-k` to set the number of candidates. `check` returns a JSON list of verdicts with a `status` and `reason`, plus evidence fields such as `official_value`, `official_year`, and `source_url` when available.

Both commands use embeddings by default. First use may download `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. Set `HF_HUB_OFFLINE=1` after the Python model is cached, or pass `--method tfidf` to either command to use keyword matching without model weights.

For `check`, `--tolerance` is a fraction and defaults to `0.05` (5% relative difference). `--pp-tolerance` defaults to `2` percentage points for indicators measured in percent. `--threshold` sets the minimum indicator match score. For a claim without a year, inspect `official_year` and `reason` to see which latest available observation was used.

### MCP for AI agents

Point your MCP client at the `numbercheck-mcp` entry point from the same editable Python installation. For a client that uses an `mcpServers` config, replace the command path below with the absolute path to your executable.

```json
{
  "mcpServers": {
    "numbercheck": {
      "command": "/absolute/path/to/numbercheck/.venv/bin/numbercheck-mcp"
    }
  }
}
```

The client launches the server over stdio. MCP uses the World Bank snapshot and the Python embedding model. For offline use, cache the model first and set `HF_HUB_OFFLINE=1` in the server process environment.

| Tool | Example arguments | Result |
| --- | --- | --- |
| `find_indicator(phrase, k=5)` | `{"phrase":"life expectancy"}` | Candidate indicators with scores and definitions |
| `check_claim(text, tolerance=0.05, pp_tolerance=2.0)` | `{"text":"In 2020, life expectancy in Japan was 84.6 years."}` | Verdicts with reasons and available evidence |

Use `find_indicator` to explore available data and `check_claim` to evaluate the statement. Keep the indicator, year, and source with any verdict you pass on, and preserve `unknown` as an unresolved check. The [stdio smoke script](eval/mcp_smoke.py) exercises both tools.

## Evaluation

### Synthetic World Bank claims

The saved run used 950 templated claims, with 760 for calibration and 190 held out. The held-out set uses separate templates and paraphrases. Python scores below use the percentage-point rule and the corresponding reference labels (`gold_pp`). The labels share the rule's tolerance, so these results measure agreement with that definition of a match.

| System and split | Claims | Verdict accuracy | Macro-F1 | Unknown precision | Unknown recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python embeddings, calibration | 760 | 0.975 | 0.975 | 0.925 | 1.000 |
| Python embeddings, held out | 190 | 0.732 | 0.738 | 0.490 | 1.000 |
| TF-IDF with the same rules, held out | 190 | 0.695 | 0.704 | 0.457 | 0.980 |

Every held-out error for Python embeddings was an answerable claim returned as `unknown`. See the [percentage-point evaluation and confusion matrices](eval/results_pp.md) and the [original relative-rule evaluation and failure examples](eval/results.md).

In the saved Node test of the browser app's quantized WASM backend, 142/190 held-out verdicts agreed with the reference labels and 187/190 agreed with the Python embedding verdict. The test compares the first extracted claim per sentence. [Browser backend parity results](web/test/parity_results_q8.md)

### Real fact-checking claims

The TSVer run used the benchmark's Our World in Data series as a separate store and passed claim text to the checker. Correctness was scored among answered claims with a Supported or Refuted reference label.

| Claims | Answered | Unknown | Answered with a mappable label | Correct | Accuracy on answered, mappable claims |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 304 | 74 | 230 (75.7%) | 64 | 43 | 0.672 |

The most common reason for returning `unknown` was failure to extract a numeric claim. The report also describes time references that led to the wrong comparison year. [TSVer setup, results, and failures](eval/tsver_results.md)

## Known limitations

- **Coverage.** The bundled World Development Indicators snapshot contains 12 indicators for 2000–2023. Coverage varies by indicator, country, and year. An omitted year can select a stale observation.
- **Language and claim types.** The default extractor works best with simple English claims that name the country and state a value. It can miss numbers written as words and lose context in changes over time, comparisons, ranges, and sentences with several numbers.
- **Indicator matching.** Unfamiliar paraphrases can cause the checker to abstain, and a similar but unrelated indicator can pass the match threshold. Inspect the definition and source even when a verdict is available. The [quantized backend report](web/test/parity_results_q8.md) shows examples of matches that cross the score cutoff in one runtime.
- **Evaluation scope.** The synthetic claims and checker share an author and a small indicator set. The TSVer score covers answered claims with mappable labels, and the reasoning behind correct TSVer verdicts was unaudited.

## Data, models, and licenses

| Material | Attribution and license |
| --- | --- |
| World Development Indicators snapshot and compact web copy | World Bank Open Data, CC BY 4.0 as documented in the project. The browser build uses a compact derivative of the bundled snapshot. Indicator metadata in [data/wb](data/wb/) credits underlying sources. The project is independent of the World Bank. [World Bank Open Data](https://data.worldbank.org/) |
| TSVer benchmark material | Strong & Vlachos, *TSVer: A Benchmark for Fact Verification Against Time-Series Evidence*. The project records CC BY-SA 4.0 for TSVer, including evaluation reports and CSVs that reproduce claim text and labels, and CC BY 4.0 for the underlying Our World in Data series. The cache of parsed claims comes from the TSVer experiment. Its redistribution terms are unconfirmed. Keep attribution and license notices, mark changes, and apply the TSVer share-alike terms to adaptations. TSVer's canary reserves the benchmark for evaluation and asks that the data stay out of training corpora. The benchmark checkout is external to this repo. [Local provenance and canary](eval/tsver_results.md) · [Upstream project](https://github.com/marekstrong/TSVer) |
| Browser model | Xenova's quantized ONNX conversion of `all-MiniLM-L6-v2`, including bundled configuration and tokenizer files. Apache-2.0 per the [third-party notices](web/app/THIRD_PARTY_NOTICES.txt). |
| Python model | `sentence-transformers/all-MiniLM-L6-v2`. License unverified in this checkout. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Bundled browser libraries | Transformers.js and Hugging Face Tokenizers for JavaScript are Apache-2.0. ONNX Runtime Web (including ONNX Runtime Common) and Hugging Face Jinja are MIT. The build ships the [third-party notices](web/app/THIRD_PARTY_NOTICES.txt). |
| Python dependencies | NumPy, scikit-learn, sentence-transformers, and MCP are declared in the [package metadata](pyproject.toml). Their license terms are unverified in this checkout. |
| numbercheck source | The project's own source license is unconfirmed. A project license file is absent from this checkout. |

## AI use disclosure

AI tools assisted in building numbercheck. OpenAI Codex assisted with this README revision. The default checker uses an embedding model to rank indicators and code to compare matched values against the snapshot. An additional experiment used Claude Haiku to parse claims while the code performed the lookups and comparisons. [Saved parser experiment](eval/tsver_llm_results.md)

## Supplementary notes

- For Python tests, install the test extra with `python -m pip install -e '.[test]'` and run `python -m pytest -q`. The [web documentation](web/README.md#check-with-node) lists the browser build checks.
- To repeat the percentage-point evaluation, run `python eval/run_eval_pp.py` with the Python embedding model available. The CLI's optional `check --store tsver` and `python eval/run_tsver.py` require the [TSVer checkout used in the saved run](eval/tsver_results.md) at `data/tsver/`. The separate LLM parser experiment is available through the evaluation scripts.
- [eval/build_readme.py](eval/build_readme.py) is the legacy report assembler. Running it overwrites this README with the older report layout.
