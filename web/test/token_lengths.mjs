import * as T from "@huggingface/transformers";
import { makeEmbedder } from "../src/embed_transformers.js";
import path from "node:path"; import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
T.env.cacheDir = path.join(here, "..", ".cache", "hf");
const dtype = process.argv[2] || "fp32";
const t0 = Date.now();
const embed = await makeEmbedder(T, { dtype });
console.log("loaded", dtype, Date.now() - t0, "ms");
const v = await embed(["life expectancy at birth", "population"]);
console.log(v[0].length, v[0].slice(0, 4));
// token counts of the 12 docs
const data = JSON.parse((await import("node:fs")).readFileSync(path.join(here, "..", "data", "wb_compact.json"), "utf8"));
const tok = embed.extractor.tokenizer;
for (const [id, ind] of Object.entries(data.indicators)) {
  const ids = tok(`${ind.name}. ${ind.note}`, { truncation: false });
  console.log(id, ids.input_ids.dims.join("x"));
}
console.log("model_max_length", tok.model_max_length);
