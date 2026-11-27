# Parity of engine.js with the Python numbercheck (950 claims)

Two runs of `node test/parity.mjs <dtype> --write` (node, onnxruntime-node). fp32 = the model that sentence-transformers uses; q8 = the 23 MB quantized file transformers.js picks by default in browsers. Browser (WASM) results are in the README (`test/browser_compare.mjs`).

---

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

---

# Parity of engine.js with the Python numbercheck (950 claims, dtype q8)

Run: node test/parity.mjs q8, onnxruntime-node (not the browser's WASM), transformers.js 4.3.2.

## Result

- status identical to Python MAIN: **946 / 950 = 99.58%** (mismatches: 4)
- extraction (claims of the rule extractor, 9 fields, all claims of the sentence) identical to the Python extractor: 950 / 950 = 100.00%
- among the 946 status-identical items, the reason text is also character-identical in 822 (86.89%); the reason text is a secondary check

## Mismatches by kind

### unknown -> inconsistent; extraction same, match score within 0.02 of the 0.38 line: 4
- t0104 "Moldova's latest obesity rate is 55.4%."
  - Python: unknown | metric 'obesity rate' could not be matched to an indicator with enough confidence (threshold 0.38) (best: SE.ADT.LITR.ZS at 0.37)
  - JS: inconsistent | No year in the claim; used the latest available year (2014). Claimed 55.4% vs official 99.36% (2014): difference 43.96 pp > tolerance 2 pp.
- t0718 "Statistics show that obesity rate in the Dominican Republic came to 37.7% in 2002."
  - Python: unknown | metric 'obesity rate' could not be matched to an indicator with enough confidence (threshold 0.38) (best: SE.ADT.LITR.ZS at 0.37)
  - JS: inconsistent | Claimed 37.7% vs official 87% (2002): difference 49.30 pp > tolerance 2 pp.
- h0072 "Back in 2010, the drinking-water access across Kiribati was put at 671.7%."
  - Python: unknown | metric 'back drinking-water access across put' could not be matched to an indicator with enough confidence (threshold 0.38) (best: SH.H2O.BASW.ZS at 0.38)
  - JS: inconsistent | Claimed 671.7% vs official 67.1728% (2010): difference 604.53 pp > tolerance 2 pp.
- h0155 "Back in 2009, the drinking-water access across Papua New Guinea was put at 31.2%."
  - Python: unknown | metric 'back drinking-water access across put' could not be matched to an indicator with enough confidence (threshold 0.38) (best: SH.H2O.BASW.ZS at 0.38)
  - JS: inconsistent | Claimed 31.2% vs official 36.8705% (2009): difference 5.67 pp > tolerance 2 pp.

## Correctness against gold_pp (verdict accuracy / macro-F1 / unknown precision / unknown recall)

| split | n | Python MAIN | JS engine |
|---|---|---|---|
| all | 950 | 0.926 / 0.926 / 0.802 / 1.000 | 0.926 / 0.926 / 0.805 / 0.993 |
| train(calibration) | 760 | 0.975 / 0.975 / 0.925 / 1.000 | 0.972 / 0.972 / 0.924 / 0.991 |
| heldout | 190 | 0.732 / 0.738 / 0.490 / 1.000 | 0.742 / 0.748 / 0.500 / 1.000 |

Positive control: Python numbers recomputed here from predictions_pp.jsonl vs the numbers printed in the original eval/results_pp.md ("MAIN, pp rule, pp gold"): all 12 values equal.
- all: recomputed [0.926,0.926,0.802,1] vs documented [0.926,0.926,0.802,1]
- train(calibration): recomputed [0.975,0.975,0.925,1] vs documented [0.975,0.975,0.925,1]
- heldout: recomputed [0.732,0.738,0.49,1] vs documented [0.732,0.738,0.49,1]

## Sensitivity control (the comparison can see differences)

Mismatching items vs Python MAIN when the JS threshold is moved away from 0.38: 0.34: 38, 0.36: 30, 0.4: 16, 0.42: 23 (at 0.38: 4).
