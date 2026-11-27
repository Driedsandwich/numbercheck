import { readFile } from "node:fs/promises";
import { makeEmbedder, MODEL_ID } from "../src/embed_transformers.js";

export async function makeWasmEmbedder(dtype, modelDir = new URL(`../.cache/hf/${MODEL_ID}/main/`, import.meta.url)) {
  // Select the web backend on import, then let the WASM loader use Node's filesystem.
  const nodeProcess = globalThis.process;
  let transformers;
  try {
    globalThis.process = undefined;
    transformers = await import("../node_modules/@huggingface/transformers/dist/transformers.min.js");
  } finally {
    globalThis.process = nodeProcess;
  }

  const wasm = transformers.env.backends.onnx.wasm;
  const stem = "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify";
  wasm.wasmPaths = { mjs: new URL(stem + ".mjs", import.meta.url).href };
  wasm.wasmBinary = await readFile(new URL(stem + ".wasm", import.meta.url));
  wasm.numThreads = 1;
  transformers.env.allowLocalModels = true;
  transformers.env.localModelPath = "/models/";
  transformers.env.allowRemoteModels = false;
  // Serve only the model files under modelDir. No HTTP request is made.
  transformers.env.fetch = async (request) => {
    const prefix = `/models/${MODEL_ID}/`;
    const filename = String(request).slice(prefix.length);
    if (!String(request).startsWith(prefix) || filename.split("/").includes("..")) {
      throw new Error(`Unexpected model request: ${request}`);
    }
    try {
      const bytes = await readFile(new URL(filename, modelDir));
      return new Response(bytes, { headers: { "content-length": bytes.length } });
    } catch (error) {
      if (error.code === "ENOENT") return new Response(null, { status: 404 });
      throw error;
    }
  };
  return makeEmbedder(transformers, { dtype, device: "wasm" });
}
