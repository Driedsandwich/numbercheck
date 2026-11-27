import { copyFile, mkdir, mkdtemp, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { MODEL_ID } from "../src/embed_transformers.js";

const web = fileURLToPath(new URL("../", import.meta.url));
const app = join(web, "app");
const dist = join(app, "dist");
const ort = "ort-wasm-simd-threaded.asyncify";
const modelFiles = ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"];
const modelCache = join(web, ".cache", "hf", MODEL_ID, "main");
const modelSizes = await Promise.all(modelFiles.map(async (file) => {
  const info = await stat(join(modelCache, file));
  return info.size;
})).catch((error) => {
  throw new Error("Could not read the local model files. See web/README.md for download steps.", { cause: error });
});
const modelBytes = modelSizes.reduce((total, size) => total + size, 0);
const index = await readFile(join(app, "index.html"), "utf8");
const files = {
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

const staging = await mkdtemp(join(app, ".dist-"));
try {
  const modelTarget = join(staging, "models", MODEL_ID);
  await Promise.all([
    mkdir(join(staging, "vendor")),
    mkdir(join(modelTarget, "onnx"), { recursive: true }),
  ]);
  await Promise.all([
    ...Object.entries(files).map(([source, target]) => copyFile(join(web, source), join(staging, target))),
    ...modelFiles.map((file) => copyFile(join(modelCache, file), join(modelTarget, file))),
    writeFile(join(staging, "index.html"), index.replace("{{MODEL_SIZE_MB}}", Math.round(modelBytes / 1_000_000))),
    writeFile(join(staging, ".nojekyll"), ""),
  ]);
  await rm(dist, { recursive: true, force: true });
  await rename(staging, dist);
  console.log(`Built ${Object.keys(files).length + modelFiles.length + 2} static files in web/app/dist.`);
  console.log(`Bundled ${modelFiles.length} model files (${modelBytes} bytes).`);
} finally {
  await rm(staging, { recursive: true, force: true });
}
