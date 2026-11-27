# Parity of engine.js with the Python numbercheck (950 claims, dtype fp32)

Run: node test/parity.mjs fp32, onnxruntime-node (not the browser's WASM), transformers.js 4.3.2.

## Result

- status identical to Python MAIN: **950 / 950 = 100.00%** (mismatches: 0)
- extraction (claims of the rule extractor, 9 fields, all claims of the sentence) identical to the Python extractor: 950 / 950 = 100.00%
- among the 950 status-identical items, the reason text is also character-identical in 950 (100.00%); the reason text is a secondary check

## Mismatches by kind

none
## Correctness against gold_pp (verdict accuracy / macro-F1 / unknown precision / unknown recall)

| split | n | Python MAIN | JS engine |
|---|---|---|---|
| all | 950 | 0.926 / 0.926 / 0.802 / 1.000 | 0.926 / 0.926 / 0.802 / 1.000 |
| train(calibration) | 760 | 0.975 / 0.975 / 0.925 / 1.000 | 0.975 / 0.975 / 0.925 / 1.000 |
| heldout | 190 | 0.732 / 0.738 / 0.490 / 1.000 | 0.732 / 0.738 / 0.490 / 1.000 |

Positive control: Python numbers recomputed here from predictions_pp.jsonl vs the numbers printed in the original eval/results_pp.md ("MAIN, pp rule, pp gold"): all 12 values equal.
- all: recomputed [0.926,0.926,0.802,1] vs documented [0.926,0.926,0.802,1]
- train(calibration): recomputed [0.975,0.975,0.925,1] vs documented [0.975,0.975,0.925,1]
- heldout: recomputed [0.732,0.738,0.49,1] vs documented [0.732,0.738,0.49,1]

## Sensitivity control (the comparison can see differences)

Mismatching items vs Python MAIN when the JS threshold is moved away from 0.38: 0.34: 44, 0.36: 25, 0.4: 2, 0.42: 20 (at 0.38: 0).
