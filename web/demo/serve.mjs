// Minimal static server for the demo (node only, no dependencies).   node demo/serve.mjs [port]
// Serves the project folder read-only; /models/ is the local copy of the Hugging Face model files (.cache/hf), used by
// "?local=1" so the demo can be checked without any outside network.  Binds to 127.0.0.1 only.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { MODEL_ID } from "../src/embed_transformers.js";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelCache = path.join(root, ".cache", "hf", MODEL_ID);
const port = Number(process.argv[2] || 8931);
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".md": "text/plain; charset=utf-8", ".gz": "application/gzip" };
http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (p.endsWith("/")) p += "index.html";
  if (p.startsWith("/models/")) p = "/.cache/hf/" + p.slice("/models/".length);
  let f = path.resolve(root, "." + p);
  if (!f.startsWith(root + path.sep) || /\/\.(?!cache\/hf\/)/.test(f.slice(root.length))) { res.writeHead(403).end("forbidden"); return; }
  // Also support the main/ layout documented for the app build.
  if (f.startsWith(modelCache + path.sep) && !fs.existsSync(f)) {
    f = path.join(modelCache, "main", path.relative(modelCache, f));
  }
  fs.stat(f, (e, st) => {
    if (e || !st.isFile()) { res.writeHead(404).end("not found: " + p); return; }
    res.writeHead(200, { "content-type": TYPES[path.extname(f)] || "application/octet-stream", "content-length": st.size,
      "cache-control": "no-store" });
    fs.createReadStream(f).pipe(res);
  });
}).listen(port, "127.0.0.1", () => console.log(`demo: http://127.0.0.1:${port}/demo/index.html`));
