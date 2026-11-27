import { loadEngine } from "./runtime.js";
import { mountApp } from "./view.js";

window.numbercheck = mountApp(document, loadEngine);
