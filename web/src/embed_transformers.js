// Embedder for engine.js built on transformers.js (all-MiniLM-L6-v2, mean pooling, normalised).
// `transformers` is the module object (import * as transformers from "@huggingface/transformers").
// It is passed in, so this file has no bare import and works from an import map in the browser or from node.
export const MODEL_ID = "Xenova/all-MiniLM-L6-v2";

export async function makeEmbedder(transformers, { dtype = "fp32", device, progress_callback } = {}) {
  const opts = { dtype };
  if (device) opts.device = device;
  if (progress_callback) opts.progress_callback = progress_callback;
  const extractor = await transformers.pipeline("feature-extraction", MODEL_ID, opts);
  const embed = async (texts) => {
    const out = [];
    for (const t of texts) {                      // one by one: no padding, same result as a batch
      const r = await extractor(t, { pooling: "mean", normalize: true });
      out.push(Array.from(r.data));
    }
    return out;
  };
  embed.extractor = extractor;
  return embed;
}
