import { createEngine, DEFAULT_THRESHOLD, Q8_THRESHOLD } from "./engine.js";
import { makeEmbedder } from "./embed_transformers.js";

export async function loadEngine(dtype, onProgress) {
  const response = await fetch(new URL("./wb_compact.json", import.meta.url));
  if (!response.ok) throw new Error("Could not load the World Bank data");
  const data = await response.json();

  const transformers = await import("./vendor/transformers.min.js");
  const wasm = transformers.env.backends.onnx.wasm;
  const wasmAsset = (extension) => new URL(`./vendor/ort-wasm-simd-threaded.asyncify.${extension}`, import.meta.url).href;
  wasm.wasmPaths = { mjs: wasmAsset("mjs"), wasm: wasmAsset("wasm") };
  wasm.numThreads = 1;
  transformers.env.allowLocalModels = false;
  transformers.env.useWasmCache = false;
  const embed = await makeEmbedder(transformers, { dtype, device: "wasm", progress_callback: onProgress });

  return createEngine({ data, embed, threshold: dtype === "q8" ? Q8_THRESHOLD : DEFAULT_THRESHOLD });
}
