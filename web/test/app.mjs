import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { setImmediate } from "node:timers/promises";
import test from "node:test";
import { JSDOM } from "jsdom";
import { makeWasmEmbedder } from "./wasm_embedder.mjs";

const dist = new URL("../app/dist/", import.meta.url);
const { createEngine, Q8_THRESHOLD } = await import(new URL("engine.js", dist));
const { mountApp } = await import(new URL("view.js", dist));
const read = (name) => readFile(new URL(name, dist), "utf8");
const open = (html) => new JSDOM(html, { url: "https://example.test/numbercheck/" });
const attribution = "Data: World Bank Open Data (CC BY 4.0). Not endorsed by the World Bank.";
const html = await read("index.html");

test("required HTML copy and links", async () => {
  const { document, Node } = open(html).window;
  const text = document.body.textContent;
  const reasons = [...document.querySelector("#unknown-reasons").content.querySelectorAll("[data-reason]")];
  const checks = [
    ["privacy", text.includes("この頁は文を外へ送りません（最初にモデルを 1 回だけ取りに行きます）")],
    ["free", text.includes("お金はかかりません")],
    ["example guide", text.includes("下の文は例。自分の文を貼ってください")],
    ["Unknown translations", reasons.length === 7 && reasons.every((p) => /[ぁ-ん]/.test(p.textContent))
      && ["国が分からない", "公式の系列がありません", "その年の値がありません"]
        .every((fragment) => reasons.some((p) => p.textContent.includes(fragment)))],
    ["percentage points", document.querySelector("#difference-points").content.textContent === "percentage points（割合の差）"],
    ["For AI agents", document.querySelector('a[href="./agents.html"]')?.textContent === "For AI agents"],
    ["data attribution", document.querySelector("footer").textContent.includes(attribution)],
    ["notices link", document.querySelectorAll('footer a[href="./THIRD_PARTY_NOTICES.txt"]').length === 1],
    ["progress has a label", document.querySelector('label[for="model-progress"]') !== null],
    ["single Check above the text", document.querySelectorAll("#check").length === 1
      && Boolean(document.querySelector("#check").compareDocumentPosition(document.querySelector("#claim-text"))
        & Node.DOCUMENT_POSITION_FOLLOWING)],
    ["results initially hidden", document.querySelector("#results").hidden && !document.querySelector("#notes").children.length],
  ];
  for (const [name, passed] of checks) assert.ok(passed, name);
  console.log(`HTML checks: ${checks.length}/${checks.length}; Japanese Unknown reasons: ${reasons.length}`);

  const agents = open(await read("agents.html")).window.document;
  for (const phrase of ["numbercheck check", "numbercheck find", "numbercheck-mcp", "find_indicator",
    "check_claim", "window.numbercheck.check(text)"]) assert.ok(agents.body.textContent.includes(phrase), phrase);
  const notices = await read("THIRD_PARTY_NOTICES.txt");
  for (const phrase of ["@huggingface/transformers", "onnxruntime-web", "Xenova/all-MiniLM-L6-v2",
    "Apache License", "MIT License"]) assert.ok(notices.includes(phrase), phrase);
});

test("q8 example, asynchronous API, annotation links, and editing", async (t) => {
  const embed = await makeWasmEmbedder("q8");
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
  assert.match(noteList.children[1].textContent, /8\.92 percentage points（割合の差）/);
  assert.match(noteList.children[2].textContent, /対応する公式の系列が見つかりません/);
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
      assert.equal(note.querySelector('[data-field="year"]').textContent, `${v.official_year} 年`);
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

  input.value = "No numbers here.";
  input.dispatchEvent(new window.Event("input"));
  assert.match(document.querySelector("#example-guide").textContent, /英語の文を貼り/);
  button.click();
  await setImmediate();
  assert.equal(document.querySelector("#empty-result").hidden, false);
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
