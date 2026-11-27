import { createEngine, Q8_THRESHOLD } from "./engine.js";
import { makeEmbedder, MODEL_ID } from "./embed_transformers.js";

export async function loadEngine(onProgress) {
  const response = await fetch(new URL("./wb_compact.json", import.meta.url));
  if (!response.ok) throw new Error("Could not load the World Bank data");
  const data = await response.json();

  const transformers = await import("./vendor/transformers.min.js");
  const wasm = transformers.env.backends.onnx.wasm;
  const wasmAsset = (extension) => new URL(`./vendor/ort-wasm-simd-threaded.asyncify.${extension}`, import.meta.url).href;
  wasm.wasmPaths = { mjs: wasmAsset("mjs"), wasm: wasmAsset("wasm") };
  wasm.numThreads = 1;
  transformers.env.allowRemoteModels = false;
  transformers.env.allowLocalModels = true;
  const models = new URL("./models/", import.meta.url);
  transformers.env.localModelPath = models.href;
  transformers.env.cacheKey = "numbercheck-models";
  transformers.env.useWasmCache = false;
  // Tokenizer discovery requires a pathname when remote lookups are disabled.
  const tokenizerPath = new URL(MODEL_ID, models).pathname;
  const embed = await makeEmbedder(transformers, {
    dtype: "q8", device: "wasm", tokenizerPath, progress_callback: onProgress,
  });

  return createEngine({ data, embed, threshold: Q8_THRESHOLD });
}
