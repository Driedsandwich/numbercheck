import { loadEngine } from "./runtime.js";
import { mountApp } from "./view.js";

const dtype = new URLSearchParams(window.location.search).get("dtype") === "fp32" ? "fp32" : "q8";
window.numbercheck = mountApp(document, (onProgress) => loadEngine(dtype, onProgress));
