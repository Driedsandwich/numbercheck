// Opens demo/index.html in the system Chrome (headless, one process) through the DevTools protocol and waits until the
// page has produced a verdict.  No puppeteer, no download.   node test/demo_check.mjs [dtype] [--remote]
//   needs: the demo server running (node demo/serve.mjs 8931).  Default: model served from the local copy (?local=1) and
//   every host except 127.0.0.1 blocked in the browser, which shows that the page needs nothing else.
//   --remote: let the page fetch the model from huggingface.co (the real first-use path); only huggingface hosts
//   are then reachable (the rest stay blocked).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const dtype = process.argv[2] && !process.argv[2].startsWith("--") ? process.argv[2] : "q8";
const remote = process.argv.includes("--remote");
const SENT = process.env.SENT || "In 2020, life expectancy in Japan was 84.6 years.";
const base = process.env.DEMO || "http://127.0.0.1:8931";
const dbg = 9331;
const click = !!process.env.CLICK;   // CLICK=1: do not auto-run; press the Check button through the DevTools protocol
const url = process.env.URL || `${base}/demo/index.html?${click ? "" : "auto=1&"}dtype=${dtype}${remote ? "" : "&local=1"}#q=${encodeURIComponent(SENT)}`;
const rules = remote ? "MAP * ~NOTFOUND , EXCLUDE 127.0.0.1 , EXCLUDE huggingface.co , EXCLUDE *.huggingface.co , EXCLUDE *.hf.co , EXCLUDE hf.co"
  : "MAP * ~NOTFOUND , EXCLUDE 127.0.0.1";
const prof = path.join(root, ".cache", process.env.PROFILE || "chrome-profile");   // reused between runs, never deleted
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", ["--headless=new", "--disable-gpu", "--no-first-run",
  "--disable-extensions", `--user-data-dir=${prof}`, `--remote-debugging-port=${dbg}`, `--host-resolver-rules=${rules}`, "about:blank"],
  { stdio: ["ignore", "ignore", "ignore"] });
const tryJson = (t) => { try { return JSON.parse(t || "null"); } catch { return t; } };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const reqs = [];
let ws, id = 0; const pending = new Map(); const logs = [];
try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    try { const l = await (await fetch(`http://127.0.0.1:${dbg}/json`)).json(); target = l.find((t) => t.type === "page"); } catch { await sleep(200); }
  }
  if (!target) throw new Error("Chrome did not open the debugging port");
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = (e) => { const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
    else if (m.method === "Runtime.consoleAPICalled") logs.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
    else if (m.method === "Runtime.exceptionThrown") logs.push("EXC " + JSON.stringify(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
    else if (m.method === "Network.responseReceived") { reqs.push(m.params.response.status + " " + m.params.response.url.replace(/^http:\/\/127.0.0.1:\d+/, "")); }
    else if (m.method === "Network.requestWillBeSent") { try { hosts.add(new URL(m.params.request.url).host); } catch {} } };
  const hosts = new Set();
  const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  await send("Runtime.enable"); await send("Network.enable"); await send("Page.enable");
  const t0 = Date.now();
  await send("Page.navigate", { url });
  const get0 = async (expr) => (await send("Runtime.evaluate", { expression: expr, returnByValue: true })).result?.result?.value;
  let state = null, clicked = false;
  while (Date.now() - t0 < Number(process.env.MAXMS || 150000)) {
    await sleep(1000);
    const r = await send("Runtime.evaluate", { expression: "document.body && document.body.dataset.state || ''", returnByValue: true });
    state = r.result?.result?.value;
    if (click && !clicked && (await get0("document.getElementById('status').textContent")).startsWith("ready")) { await send("Runtime.evaluate", { expression: "document.getElementById('check').click()" }); clicked = true; }
    if (state === "done" || state === "error" || logs.some((l) => l.startsWith("EXC"))) break;
  }
  const ms = Date.now() - t0;
  if (process.env.OUT) { const raw = await get0("document.getElementById('json') ? document.getElementById('json').textContent : ''"); (await import('node:fs')).writeFileSync(process.env.OUT, raw || ''); }
  const get = async (expr) => (await send("Runtime.evaluate", { expression: expr, returnByValue: true })).result?.result?.value;
  console.log(JSON.stringify({ url, dtype, remote, state, ms,
    status: await get("document.getElementById('status').textContent"),
    verdicts: (() => { return null; })() ?? tryJson(await get("document.getElementById('json') ? document.getElementById('json').textContent : 'null'")),
    error: await get("document.body.dataset.error || ''"),
    hosts_requested: [...hosts], responses: reqs.filter((r) => !r.includes("/node_modules/") || !r.startsWith("200")), console: logs.slice(0, 8) }, null, 1));
  assert.equal(state, "done", await get("document.body.dataset.error || document.getElementById('status')?.textContent"));
} finally { try { ws?.close(); } catch {} chrome.kill("SIGKILL"); await sleep(300); }
process.exit(0);
