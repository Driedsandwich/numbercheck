"""Run the evaluation: main system vs baselines B1 and B2 on eval/testset.jsonl.

Systems
  MAIN  rule-based extractor + embedding matcher (all-MiniLM-L6-v2) + verify rules
  B1    same extractor + same verify rules, but a keyword (TF-IDF) matcher
  B2    "always consistent if a number and a country are present", else unknown

The match-confidence thresholds of MAIN and B1 are calibrated on the NON-held-out
("train") split only (grid sweep, objective = verdict macro-F1), then applied
unchanged to the held-out split.

Outputs (in eval/): results.csv, results.md, predictions.jsonl, calibration.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from numbercheck.data import load_dataset  # noqa: E402
from numbercheck.extract import extract_claims  # noqa: E402
from numbercheck.match import get_matcher  # noqa: E402
from numbercheck.verify import check_claim, DEFAULT_THRESHOLDS, DEFAULT_TOLERANCE  # noqa: E402

LABELS = ["consistent", "inconsistent", "unknown"]
# None = the original all-relative rule (reproduces eval/results.md); eval/run_eval_pp.py sets 2.0 (pp rule for % indicators)
PP_TOL = None


class Memo:
    """Wrap a matcher so repeated lookups (threshold sweeps) are computed once."""

    def __init__(self, m):
        self.m, self.method, self.cache = m, m.method, {}

    def find(self, phrase, k=5):
        key = (phrase, k)
        if key not in self.cache:
            self.cache[key] = self.m.find(phrase, k)
        return self.cache[key]


def prf(gold, pred, label):
    tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
    fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
    fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
    prec = tp / (tp + fp) if tp + fp else 0.0     # zero-division -> 0.0 (stated in the report)
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def metrics(gold, pred):
    n = len(gold)
    acc = sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0
    f1s = [prf(gold, pred, l)[2] for l in LABELS]
    up, ur, uf = prf(gold, pred, "unknown")
    return dict(n=n, verdict_acc=acc, macro_f1=float(np.mean(f1s)), unk_precision=up, unk_recall=ur, unk_f1=uf)


def confusion(gold, pred):
    m = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        m[g][p] += 1
    return m


def run_system(items, system, thr=None, claims_cache=None):
    """Return list of dict(pred, reason, indicator_pred, top1)."""
    out = []
    ds = load_dataset()
    for it in items:
        claims = claims_cache[it["id"]]
        if not claims:
            out.append(dict(pred="unknown", reason="no numeric claim extracted", indicator=None, top1=None))
            continue
        c = claims[0]
        if system == "B2":
            ok = bool(c.country)
            out.append(dict(pred="consistent" if ok else "unknown",
                            reason="number and country present" if ok else "no country", indicator=None, top1=None))
            continue
        matcher = MATCHERS["embed" if system == "MAIN" else "tfidf"]
        v = check_claim(c, tolerance=DEFAULT_TOLERANCE, threshold=thr, dataset=ds, matcher=matcher, pp_tolerance=PP_TOL)
        cands = matcher.find(c.metric, 1) if c.metric.strip() else []
        out.append(dict(pred=v.status, reason=v.reason, indicator=v.indicator_id,
                        top1=cands[0].indicator_id if cands else None))
    return out


def sweep(items, system, grid, claims_cache):
    best = None
    rows = []
    gold = [it["label"] for it in items]
    for t in grid:
        res = run_system(items, system, t, claims_cache)
        m = metrics(gold, [r["pred"] for r in res])
        rows.append((float(t), m["macro_f1"], m["verdict_acc"]))
        if best is None or m["macro_f1"] > best[1] + 1e-12:
            best = (float(t), m["macro_f1"], m["verdict_acc"])
    return best, rows


def fmt(x):
    return f"{x:.3f}"


def main():
    items = [json.loads(l) for l in open(HERE / "testset.jsonl", encoding="utf-8")]
    train = [i for i in items if i["split"] == "train"]
    held = [i for i in items if i["split"] == "heldout"]
    global MATCHERS
    MATCHERS = {"embed": Memo(get_matcher("embed")), "tfidf": Memo(get_matcher("tfidf"))}
    claims_cache = {it["id"]: extract_claims(it["text"]) for it in items}

    # ---- extraction diagnostics (against gold) -------------------------------------
    ds = load_dataset()
    ext = Counter()
    for it in items:
        cl = claims_cache[it["id"]]
        ext["n"] += 1
        if not cl:
            ext["no_claim"] += 1
            continue
        c = cl[0]
        if it["kind"] != "unk_country":
            ext["country_ok"] += c.country_id == it["country_id"]
            ext["country_n"] += 1
        else:
            ext["unlisted_country_flagged"] += (c.country_id is None and c.country is not None)
            ext["unlisted_n"] += 1
        ext["year_ok"] += c.year == it["year"]
        gv = it["gold_value"]
        if gv is not None:
            ext["value_n"] += 1
            ext["value_ok"] += abs(c.scaled_value - gv) <= 1e-9 * max(1.0, abs(gv))
    # ---- calibration on train only ----------------------------------------------------
    cal = {}
    for system, grid in (("MAIN", np.arange(0.05, 0.91, 0.01)), ("B1", np.arange(0.0, 0.61, 0.01))):
        best, rows = sweep(train, system, grid, claims_cache)
        cal[system] = dict(threshold=round(best[0], 2), train_macro_f1=best[1], train_verdict_acc=best[2])
    (HERE / "calibration.json").write_text(json.dumps(cal, indent=2))
    thr = {"MAIN": cal["MAIN"]["threshold"], "B1": cal["B1"]["threshold"]}
    defaults_ok = (abs(DEFAULT_THRESHOLDS["embed"] - thr["MAIN"]) < 1e-9 and abs(DEFAULT_THRESHOLDS["tfidf"] - thr["B1"]) < 1e-9)

    # ---- final runs ---------------------------------------------------------------------
    results = {}
    preds = {}
    for system in ("MAIN", "B1", "B2"):
        res = run_system(items, system, thr.get(system), claims_cache)
        preds[system] = res
    idx = {it["id"]: k for k, it in enumerate(items)}

    rows_csv = []
    table = {}
    for system in ("MAIN", "B1", "B2"):
        for sname, subset in (("all", items), ("train(calibration)", train), ("heldout", held)):
            gold = [it["label"] for it in subset]
            pr = [preds[system][idx[it["id"]]]["pred"] for it in subset]
            m = metrics(gold, pr)
            # indicator top-1 on answerable claims
            ans = [it for it in subset if it["label"] != "unknown"]
            if system == "B2":
                m["indicator_top1"] = None
            else:
                ok = sum(1 for it in ans if preds[system][idx[it["id"]]]["top1"] == it["indicator"])
                m["indicator_top1"] = ok / len(ans) if ans else 0.0
            m["n_answerable"] = len(ans)
            table[(system, sname)] = m
            rows_csv.append(dict(system=system, split=sname, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                                 for k, v in m.items()}))
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["system", "split", "n", "n_answerable", "indicator_top1", "verdict_acc",
                                          "macro_f1", "unk_precision", "unk_recall", "unk_f1"])
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: r.get(k) for k in w.fieldnames})

    # per-kind accuracy (MAIN)
    kinds = sorted({it["kind"] for it in items})
    kind_rows = []
    for kd in kinds:
        for system in ("MAIN", "B1", "B2"):
            sub = [it for it in items if it["kind"] == kd]
            sub_h = [it for it in sub if it["split"] == "heldout"]
            a = np.mean([preds[system][idx[it["id"]]]["pred"] == it["label"] for it in sub])
            ah = np.mean([preds[system][idx[it["id"]]]["pred"] == it["label"] for it in sub_h]) if sub_h else float("nan")
            kind_rows.append((kd, system, len(sub), a, len(sub_h), ah))

    # failures (MAIN): round-robin over kinds, deterministic order
    fails = [it for it in items if preds["MAIN"][idx[it["id"]]]["pred"] != it["label"]]
    byk = defaultdict(list)
    for it in sorted(fails, key=lambda x: x["split"] != "heldout"):   # held-out failures first
        byk[it["kind"]].append(it)
    picked = []
    while len(picked) < 5 and any(byk.values()):
        for k in sorted(byk):
            if byk[k] and len(picked) < 5:
                picked.append(byk[k].pop(0))
    pm = [{"id": it["id"], "split": it["split"], "kind": it["kind"], "text": it["text"], "gold": it["label"],
           "pred": preds["MAIN"][idx[it["id"]]]["pred"], "reason": preds["MAIN"][idx[it["id"]]]["reason"]}
          for it in picked]

    with open(HERE / "predictions.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            k = idx[it["id"]]
            f.write(json.dumps({"id": it["id"], "split": it["split"], "kind": it["kind"], "gold": it["label"],
                                "MAIN": preds["MAIN"][k]["pred"], "B1": preds["B1"][k]["pred"],
                                "B2": preds["B2"][k]["pred"], "text": it["text"],
                                "MAIN_reason": preds["MAIN"][k]["reason"]}, ensure_ascii=False) + "\n")

    # ---- markdown --------------------------------------------------------------------------
    L = []
    L.append("# numbercheck evaluation results\n")
    L.append(f"Generated by `eval/run_eval.py` from `eval/testset.jsonl` ({len(items)} claims: "
             f"{len(train)} train / {len(held)} held-out).  Synthetic, templated claims - easier than real-world text.\n")
    L.append(f"Tolerance {DEFAULT_TOLERANCE:.0%}.  Match-confidence thresholds were calibrated on the train split only "
             f"(grid sweep, objective = verdict macro-F1): MAIN (embeddings) = {thr['MAIN']:.2f} "
             f"(train macro-F1 {cal['MAIN']['train_macro_f1']:.3f}), B1 (TF-IDF) = {thr['B1']:.2f} "
             f"(train macro-F1 {cal['B1']['train_macro_f1']:.3f}).  verify.DEFAULT_THRESHOLDS match the calibration: "
             f"{'yes' if defaults_ok else 'NO - update verify.py'}.\n")
    L.append("Macro-F1 is the unweighted mean of F1 over {consistent, inconsistent, unknown}; a class with no predicted "
             "or no gold items gets precision/recall/F1 = 0 (so B2's 'inconsistent' F1 is 0).  "
             "Indicator top-1 = the matcher's best indicator for the extracted metric phrase equals the gold indicator, "
             "over answerable claims (gold label consistent/inconsistent); B2 has no matcher.\n")
    for sname in ("all", "train(calibration)", "heldout"):
        L.append(f"\n## Split: {sname}\n")
        L.append("| system | n | indicator top-1 | verdict accuracy | macro-F1 | unknown precision | unknown recall |")
        L.append("|---|---|---|---|---|---|---|")
        names = {"MAIN": "MAIN (embeddings)", "B1": "B1 (keyword/TF-IDF + same rules)", "B2": "B2 (always consistent)"}
        for system in ("MAIN", "B1", "B2"):
            m = table[(system, sname)]
            top1 = "n/a" if m["indicator_top1"] is None else f"{m['indicator_top1']:.3f} (n={m['n_answerable']})"
            L.append(f"| {names[system]} | {m['n']} | {top1} | {fmt(m['verdict_acc'])} | {fmt(m['macro_f1'])} | "
                     f"{fmt(m['unk_precision'])} | {fmt(m['unk_recall'])} |")
    L.append("\n## Confusion matrices (rows = gold, columns = predicted)\n")
    for system in ("MAIN", "B1", "B2"):
        for sname, subset in (("all", items), ("heldout", held)):
            gold = [it["label"] for it in subset]
            pr = [preds[system][idx[it["id"]]]["pred"] for it in subset]
            cm = confusion(gold, pr)
            L.append(f"\n{system} - {sname}\n")
            L.append("| gold \\ pred | consistent | inconsistent | unknown |")
            L.append("|---|---|---|---|")
            for g in LABELS:
                L.append(f"| {g} | " + " | ".join(str(cm[g][p]) for p in LABELS) + " |")
    L.append("\n## Verdict accuracy by claim kind (all splits; held-out in brackets)\n")
    L.append("| kind | n | MAIN | B1 | B2 |")
    L.append("|---|---|---|---|---|")
    for kd in kinds:
        cells = {}
        n = None
        for (k2, s, nn, a, nh, ah) in kind_rows:
            if k2 == kd:
                n = (nn, nh)
                cells[s] = f"{a:.3f} ({ah:.3f})" if nh else f"{a:.3f} (-)"
        L.append(f"| {kd} | {n[0]} ({n[1]}) | {cells['MAIN']} | {cells['B1']} | {cells['B2']} |")
    L.append("\n## Extraction diagnostics (rule-based extractor vs gold)\n")
    L.append(f"- no claim extracted: {ext['no_claim']}/{ext['n']}")
    L.append(f"- country id correct (claims with a listed country): {ext['country_ok']}/{ext['country_n']}")
    L.append(f"- unlisted country recognised as 'not in snapshot': {ext['unlisted_country_flagged']}/{ext['unlisted_n']}")
    L.append(f"- year correct (incl. no-year claims): {ext['year_ok']}/{ext['n']}")
    L.append(f"- claimed value (after scale) correct: {ext['value_ok']}/{ext['value_n']}")
    # how did MAIN reach "unknown" for the unanswerable-metric claims?
    def why(reason):
        return ("rejected by match threshold" if "enough confidence" in reason else
                "unit does not fit best indicator" if "does not fit" in reason else
                "no value for that year" if "no value" in reason else "other")
    L.append("\n## How MAIN reached 'unknown' on unk_metric claims (metric not in the snapshot)\n")
    L.append("| reason | all | held-out |")
    L.append("|---|---|---|")
    um = [it for it in items if it["kind"] == "unk_metric" and preds["MAIN"][idx[it["id"]]]["pred"] == "unknown"]
    cats = Counter(why(preds["MAIN"][idx[it["id"]]]["reason"]) for it in um)
    cath = Counter(why(preds["MAIN"][idx[it["id"]]]["reason"]) for it in um if it["split"] == "heldout")
    for k in sorted(cats):
        L.append(f"| {k} | {cats[k]} | {cath.get(k, 0)} |")
    n_um = sum(1 for it in items if it["kind"] == "unk_metric")
    L.append(f"\n({len(um)} of {n_um} unk_metric claims ended as unknown. Those not rejected by the match threshold were "
             f"caught only by the later unit/value rules; without them they would have been compared with another indicator.)")
    L.append("\n## Five failure examples (MAIN; held-out first, one per claim kind in turn)\n")
    for p in pm:
        L.append(f"- `{p['id']}` ({p['split']}, {p['kind']}): \"{p['text']}\"  gold = **{p['gold']}**, predicted = "
                 f"**{p['pred']}**.  Reason given: {p['reason']}")
    n_fail = len(fails)
    L.append(f"\n(MAIN has {n_fail} errors in total; {len(pm)} shown.)")
    (HERE / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- console summary ----------------------------------------------------------------------
    print("\n".join(L))
    print("\n=== SUMMARY ===")
    for sname in ("all", "heldout"):
        for system in ("MAIN", "B1", "B2"):
            m = table[(system, sname)]
            t1 = "n/a" if m["indicator_top1"] is None else f"{m['indicator_top1']:.3f}"
            print(f"{sname:8s} {system:5s} top1={t1} acc={m['verdict_acc']:.3f} macroF1={m['macro_f1']:.3f} "
                  f"unkP={m['unk_precision']:.3f} unkR={m['unk_recall']:.3f}")


if __name__ == "__main__":
    main()
