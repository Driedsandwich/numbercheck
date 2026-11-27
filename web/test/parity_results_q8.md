# Parity of engine.js with the Python numbercheck (950 claims, dtype q8)

Run: node test/parity.mjs q8, the browser app’s WASM backend in Node, threshold 0.37, transformers.js 4.3.2.

## Result

- evaluation after initialization: 1359 ms total, 1.43 ms per item on average, with the engine’s phrase cache

- status identical to Python MAIN: **935 / 950 = 98.42%** (mismatches: 15)
- extraction (claims of the rule extractor, 9 fields, all claims of the sentence) identical to the Python extractor: 950 / 950 = 100.00%
- among the 935 status-identical items, the reason text is also character-identical in 765 (81.82%); the reason text is a secondary check

## Mismatches by kind

### unknown -> inconsistent; extraction same, match score within 0.02 of its runtime threshold: 9
- t0104 "Moldova's latest obesity rate is 55.4%."
  - Python: unknown | metric 'obesity rate' could not be matched to an indicator with enough confidence (threshold 0.38) (best: SE.ADT.LITR.ZS at 0.37)
  - JS: inconsistent | No year in the claim; used the latest available year (2014). Claimed 55.4% vs official 99.36% (2014): difference 43.96 pp > tolerance 2 pp.
- t0447 "According to official data, size of the economy in Dominica reached $934.6 million in 2022."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: inconsistent | Claimed 9.346e+08 vs official 6.23063e+08 (2022): relative difference 50.0% > tolerance 5%.
- t0532 "Size of the economy in Tuvalu was $61.6 million (2018)."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: inconsistent | Claimed 6.16e+07 vs official 4.8027e+07 (2018): relative difference 28.3% > tolerance 5%.
- t0718 "Statistics show that obesity rate in the Dominican Republic came to 37.7% in 2002."
  - Python: unknown | metric 'obesity rate' could not be matched to an indicator with enough confidence (threshold 0.38) (best: SE.ADT.LITR.ZS at 0.37)
  - JS: inconsistent | Claimed 37.7% vs official 87% (2002): difference 49.30 pp > tolerance 2 pp.
- t0751 "Channel Islands's size of the economy stood at $6.6 billion in 2005."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: inconsistent | Claimed 6.6e+09 vs official 8.82727e+09 (2005): relative difference 25.2% > tolerance 5%.

### unknown -> consistent; extraction same, match score within 0.02 of its runtime threshold: 6
- t0009 "As of 2015, size of the economy in Cambodia is estimated at $24.2 billion."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: consistent | Claimed 2.42e+10 vs official 2.41742e+10 (2015): relative difference 0.1% <= tolerance 5%.
- t0079 "Macau's latest size of the economy is $45.6 billion."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: consistent | No year in the claim; used the latest available year (2023). Claimed 4.56e+10 vs official 4.56265e+10 (2023): relative difference 0.1% <= tolerance 5%.
- t0260 "According to official data, size of the economy in the Solomon Islands reached $419.8 million in 2000."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: consistent | Claimed 4.198e+08 vs official 4.19843e+08 (2000): relative difference 0.0% <= tolerance 5%.
- t0504 "According to official data, size of the economy in Cyprus reached $23.2 billion in 2014."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: consistent | Claimed 2.32e+10 vs official 2.32259e+10 (2014): relative difference 0.1% <= tolerance 5%.
- t0572 "Statistics show that size of the economy in Liechtenstein came to $6.4 billion in 2013."
  - Python: unknown | metric 'size economy' could not be matched to an indicator with enough confidence (threshold 0.38) (best: NY.GDP.PCAP.CD at 0.36)
  - JS: consistent | Claimed 6.4e+09 vs official 6.39171e+09 (2013): relative difference 0.1% <= tolerance 5%.

## Correctness against gold_pp (verdict accuracy / macro-F1 / unknown precision / unknown recall)

| split | n | Python MAIN | JS engine | JS correct | JS/Python equal |
|---|---|---|---|---|---|
| all | 950 | 0.926 / 0.926 / 0.802 / 1.000 | 0.938 / 0.938 / 0.831 / 0.993 | 891/950 | 935/950 |
| train(calibration) | 760 | 0.975 / 0.975 / 0.925 / 1.000 | 0.986 / 0.985 / 0.963 / 0.991 | 749/760 | 748/760 |
| heldout | 190 | 0.732 / 0.738 / 0.490 / 1.000 | 0.747 / 0.753 / 0.505 / 1.000 | 142/190 | 187/190 |

Positive control: Python numbers recomputed here from predictions_pp.jsonl vs the numbers printed in the original eval/results_pp.md ("MAIN, pp rule, pp gold"): all 12 values equal.
- all: recomputed [0.926,0.926,0.802,1] vs documented [0.926,0.926,0.802,1]
- train(calibration): recomputed [0.975,0.975,0.925,1] vs documented [0.975,0.975,0.925,1]
- heldout: recomputed [0.732,0.738,0.49,1] vs documented [0.732,0.738,0.49,1]
