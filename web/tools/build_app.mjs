import { copyFile, mkdir, mkdtemp, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const web = fileURLToPath(new URL("../", import.meta.url));
const app = join(web, "app");
const dist = join(app, "dist");
const staging = await mkdtemp(join(app, ".dist-"));
const ort = "ort-wasm-simd-threaded.asyncify";
const files = {
  "app/index.html": "index.html",
  "app/agents.html": "agents.html",
  "app/styles.css": "styles.css",
  "app/app.js": "app.js",
  "app/runtime.js": "runtime.js",
  "app/view.js": "view.js",
  "app/THIRD_PARTY_NOTICES.txt": "THIRD_PARTY_NOTICES.txt",
  "src/engine.js": "engine.js",
  "src/embed_transformers.js": "embed_transformers.js",
  "data/wb_compact.json": "wb_compact.json",
  "node_modules/@huggingface/transformers/dist/transformers.min.js": "vendor/transformers.min.js",
  [`node_modules/onnxruntime-web/dist/${ort}.mjs`]: `vendor/${ort}.mjs`,
  [`node_modules/onnxruntime-web/dist/${ort}.wasm`]: `vendor/${ort}.wasm`,
};

try {
  await mkdir(join(staging, "vendor"));
  await Promise.all(Object.entries(files).map(([source, target]) =>
    copyFile(join(web, source), join(staging, target))));
  await writeFile(join(staging, ".nojekyll"), "");
  await rm(dist, { recursive: true, force: true });
  await rename(staging, dist);
  console.log(`Built ${Object.keys(files).length + 1} static files in web/app/dist.`);
} finally {
  await rm(staging, { recursive: true, force: true });
}
