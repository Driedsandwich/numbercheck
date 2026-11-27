import assert from "node:assert/strict";
import { readFile, stat } from "node:fs/promises";
import { setImmediate } from "node:timers/promises";
import test from "node:test";
import { JSDOM } from "jsdom";
import { makeWasmEmbedder } from "./wasm_embedder.mjs";

const dist = new URL("../app/dist/", import.meta.url);
const { MODEL_ID } = await import(new URL("embed_transformers.js", dist));
const { createEngine, Q8_THRESHOLD } = await import(new URL("engine.js", dist));
const { mountApp } = await import(new URL("view.js", dist));
const read = (name) => readFile(new URL(name, dist), "utf8");
const open = (html) => new JSDOM(html, { url: "https://example.test/numbercheck/" });
const attribution = "Data: World Bank Open Data (CC BY 4.0). Not endorsed by the World Bank.";
const html = await read("index.html");

test("required HTML copy and links", async () => {
  const { document, Node } = open(html).window;
  const reasons = [...document.querySelector("#unknown-reasons").content.querySelectorAll("[data-reason]")];
  const expectedReasons = {
    country_not_found: "Country not recognized",
    country_unavailable: "No matching official series",
    metric_not_found: "No matching official series",
    indicator_unmatched: "No matching official series",
    unit_mismatch: "No matching official series",
    series_unavailable: "No matching official series",
    year_unavailable: "No value for that year",
  };
  const modelFiles = ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"];
  const sizes = await Promise.all(modelFiles.map(async (file) =>
    (await stat(new URL(`models/${MODEL_ID}/${file}`, dist))).size));
  const totalMB = Math.round(sizes.reduce((total, size) => total + size, 0) / 1_000_000);
  const privacy = document.querySelector(".privacy").textContent;
  const checks = [
    ["English page language", document.documentElement.lang === "en"],
    ["privacy", privacy.startsWith(`Your text never leaves this page. The model is loaded from this site once (about ${totalMB} MB).`)],
    ["free", privacy.endsWith(" Free.")],
    ["example guide", document.querySelector("#example-guide").textContent === "The text below is an example. Paste your own text."],
    ["Match rule", document.querySelector("#match-rule").textContent === "Match = within 2 percentage points for % indicators, within 5% otherwise"],
    ["For AI agents", document.querySelector('a[href="./agents.html"]')?.textContent === "For AI agents: API / MCP"],
    ["data attribution", document.querySelector("footer").textContent.includes(attribution)],
    ["notices link", document.querySelectorAll('footer a[href="./THIRD_PARTY_NOTICES.txt"]').length === 1],
    ["progress has a label", document.querySelector('label[for="model-progress"]')?.textContent === "Loading the model"],
    ["single Check below the text", document.querySelectorAll("#check").length === 1
      && Boolean(document.querySelector("#claim-text").compareDocumentPosition(document.querySelector("#check"))
        & Node.DOCUMENT_POSITION_FOLLOWING)],
    ["Check privacy", document.querySelector("#check").getAttribute("aria-describedby") === "check-privacy"
      && document.querySelector("#check-privacy").textContent === "Your text stays here."],
    ["results initially hidden", document.querySelector("#results").hidden && !document.querySelector("#notes").children.length],
  ];
  for (const [name, passed] of checks) assert.ok(passed, name);
  assert.equal(reasons.length, Object.keys(expectedReasons).length);
  assert.deepEqual(Object.fromEntries(reasons.map((p) => [p.dataset.reason, p.textContent])), expectedReasons);
  console.log(`Main HTML checks: ${checks.length}/${checks.length}. English Unknown reasons: ${reasons.length}/${reasons.length}.`);

  const agents = open(await read("agents.html")).window.document;
  const agentPhrases = ["Install from the repository root.", "numbercheck check", "numbercheck find",
    "numbercheck-mcp", "Returns possible indicators with confidence scores and definitions.",
    "Checks numeric claims in the text and returns a verdict for each.", "window.numbercheck.check(text)",
    "The result is an empty array if there are no numeric claims to check."];
  assert.equal(agents.documentElement.lang, "en");
  for (const phrase of agentPhrases) assert.ok(agents.body.textContent.includes(phrase), phrase);
  console.log(`Agent page checks: ${agentPhrases.length + 1}/${agentPhrases.length + 1}.`);
  const notices = await read("THIRD_PARTY_NOTICES.txt");
  const noticePhrases = ["@huggingface/transformers", "onnxruntime-web", MODEL_ID,
    "bundled in models/", "licensed under Apache-2.0", "Apache License", "MIT License"];
  for (const phrase of noticePhrases) assert.ok(notices.includes(phrase), phrase);
  console.log(`Third-party notice checks: ${noticePhrases.length}/${noticePhrases.length}.`);
});

test("q8 example, asynchronous API, annotation links, and editing", async (t) => {
  const embed = await makeWasmEmbedder("q8", new URL(`models/${MODEL_ID}/`, dist));
  t.after(() => embed.extractor.dispose());
  const data = JSON.parse(await read("wb_compact.json"));
  const engine = await createEngine({ data, embed, threshold: Q8_THRESHOLD });
  const { window } = open(html);
  t.after(() => window.close());
  const { document } = window;
  const input = document.querySelector("#claim-text");
  const button = document.querySelector("#check");
  const results = document.querySelector("#results");
  const noteList = document.querySelector("#notes");
  const markList = document.querySelector("#annotated-text");
  const example = input.value;

  window.numbercheck = mountApp(document, async (onProgress) => {
    onProgress({ status: "progress", file: "onnx/model_quantized.onnx", loaded: 1, total: 2 });
    return engine;
  });
  assert.equal(document.querySelector("#model-progress-value").textContent, "50%");
  assert.ok(results.hidden);

  const verdicts = await window.numbercheck.check(example);
  assert.deepEqual(verdicts.map((v) => v.status), ["consistent", "inconsistent", "unknown"]);
  assert.ok(results.hidden, "a programmatic check does not populate the page");
  await assert.rejects(window.numbercheck.check(null), TypeError);

  button.click();
  await setImmediate();
  assert.equal(results.hidden, false);
  assert.equal(noteList.children.length, verdicts.length);
  const statuses = Array.from(noteList.querySelectorAll('[data-field="status"]'), (field) => field.textContent);
  assert.deepEqual(statuses, ["Match", "Mismatch", "Unknown"]);
  const field = (i, name) => noteList.children[i].querySelector(`[data-field="${name}"]`);
  assert.equal(field(0, "difference-label").textContent, "Relative difference");
  assert.equal(field(0, "difference-value").textContent, "<0.01%");
  assert.equal(field(1, "difference-value").textContent, "8.92 pp");
  assert.equal(field(1, "difference-label").textContent, "Difference in percentage points");
  assert.equal(field(2, "unknown").textContent, "No matching official series");
  assert.equal(field(2, "difference").hidden, true);
  assert.equal(field(0, "official").textContent, "US$ 8,930");
  assert.equal(field(0, "official").title, `US$ ${verdicts[0].official_value}`);
  assert.equal(field(1, "official").textContent, "89.2%");
  assert.equal(field(1, "official").title, `${verdicts[1].official_value}%`);
  assert.equal(field(2, "official").textContent, "—");
  assert.equal(document.querySelector("#match-rule").hidden, false);
  assert.equal(document.querySelector("#edit").hidden, false);
  assert.equal(noteList.children[2].querySelector('[data-field="url"]').hidden, true);

  verdicts.forEach((v, i) => {
    const number = i + 1;
    const link = markList.querySelector(`#claim-${number}`);
    const note = noteList.children[i];
    assert.equal(link.querySelector("mark").textContent, v.claim.value_text);
    assert.equal(link.getAttribute("href"), `#${note.id}`);
    assert.equal(note.querySelector(".note-back").getAttribute("href"), `#${link.id}`);
    assert.ok(document.getElementById(link.getAttribute("aria-describedby")));
    if (v.source_url) {
      assert.equal(note.querySelector('[data-field="url"]').getAttribute("href"), v.source_url);
      assert.equal(note.querySelector('[data-field="year"]').textContent, String(v.official_year));
      assert.equal(note.querySelector('[data-field="indicator"]').textContent, v.indicator_name);
    }
  });
  const cleanCopy = markList.cloneNode(true);
  cleanCopy.querySelectorAll("sup, .visually-hidden").forEach((element) => element.remove());
  assert.equal(cleanCopy.textContent, example);

  document.querySelector("#edit").click();
  assert.equal(document.activeElement, input);
  assert.equal(input.value, example);
  assert.ok(results.hidden);
  assert.ok(document.querySelector("#match-rule").hidden);
  assert.ok(document.querySelector("#edit").hidden);

  input.value = "No numbers here.";
  input.dispatchEvent(new window.Event("input"));
  assert.equal(document.querySelector("#example-guide").textContent, "Paste English text and press Check.");
  button.click();
  await setImmediate();
  assert.equal(document.querySelector("#empty-result").hidden, false);
  assert.equal(document.querySelector("#match-rule").hidden, true);
  assert.equal(noteList.children.length, 0);
});

test("extraction anchors repeated values and preserves the original whitespace", async () => {
  const data = JSON.parse(await read("wb_compact.json"));
  const engine = await createEngine({ data, embed: async (strings) => strings.map(() => [0]) });
  const text = "  In the U.S.,  5  million people use the internet.\n\nIn the U.K., population is 5 million people;   ";
  const claims = engine.extractClaims(text);
  assert.equal(claims.length, 2);
  assert.deepEqual(claims.map((c) => text.slice(...c.span)), ["5  million people", "5 million people"]);
  assert.equal(claims[0].span[0], text.indexOf("5"));
  assert.equal(claims[1].span[0], text.lastIndexOf("5"));
  assert.ok(claims[1].raw.endsWith(";"));
});
