"""Re-run the evaluation with the percentage-point (pp) rule for share (%) indicators and compare with the
previous (all-relative) run.

Inputs : eval/testset.jsonl (unchanged, NOT regenerated), eval/prev_relative/results.md (the previous run, copied
         before this script existed; the 'previous' numbers are parsed from it, not retyped).
Outputs: eval/results_pp.md, eval/results_pp.csv, eval/predictions_pp.jsonl   (results.md etc. are not touched)

Gold labels: the synthetic set was labelled with the 5 % relative rule.  For claims whose gold indicator is a share
in % and whose label is consistent/inconsistent, a second gold ("gold_pp") is derived from the stored official value
(`official_value`, the table lookup made when the set was built) and the claimed number (`gold_value`):
consistent iff |claimed - official| <= 2 pp.  check_claim is not used to make labels.
Thresholds (match confidence) are the ones in eval/calibration.json (calibrated on the old gold); a recalibration
on the pp gold is run for information only and is not applied.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_eval as R  # noqa: E402
from numbercheck.data import load_dataset  # noqa: E402
from numbercheck.extract import extract_claims  # noqa: E402
from numbercheck.match import get_matcher  # noqa: E402
from numbercheck.verify import DEFAULT_PP_TOLERANCE, DEFAULT_THRESHOLDS  # noqa: E402

SYS_NAMES = {"MAIN": "MAIN (embeddings)", "B1": "B1 (keyword/TF-IDF + same rules)", "B2": "B2 (always consistent)"}
SPLITS = ("all", "train(calibration)", "heldout")


def parse_prev(path: Path) -> dict:
    """{(split, system): dict(n, top1, acc, f1, up, ur)} from the '## Split:' tables of the previous results.md"""
    out, split = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## Split: (.+)$", line)
        if m:
            split = m.group(1).strip()
            continue
        if split and line.startswith("| ") and not line.startswith("| system") and not line.startswith("|---"):
            c = [x.strip() for x in line.strip("|").split("|")]
            sysname = "MAIN" if c[0].startswith("MAIN") else "B1" if c[0].startswith("B1") else "B2"
            out[(split, sysname)] = dict(n=int(c[1]), top1=c[2], acc=float(c[3]), f1=float(c[4]),
                                         up=float(c[5]), ur=float(c[6]))
        if line.startswith("## Confusion"):
            split = None
    return out


def main():
    items = [json.loads(l) for l in open(HERE / "testset.jsonl", encoding="utf-8")]
    ds = load_dataset()
    # ---- second gold --------------------------------------------------------------------------------
    changes = Counter()
    kinds_n = Counter()
    for it in items:
        it["gold_old"] = it["label"]
        it["gold_pp"] = it["label"]
        if it["label"] in ("consistent", "inconsistent") and it["indicator"] and \
                ds.indicators[it["indicator"]].unit_kind == "percent":
            it["is_pct"] = True
            diff = abs(it["gold_value"] - it["official_value"])
            it["gold_pp"] = "consistent" if round(diff, 12) <= round(DEFAULT_PP_TOLERANCE, 12) else "inconsistent"
        else:
            it["is_pct"] = False
        kinds_n[it["kind"]] += it["is_pct"]
        if it["gold_pp"] != it["gold_old"]:
            changes[(it["kind"], it["gold_old"], it["gold_pp"])] += 1
    train = [i for i in items if i["split"] == "train"]
    held = [i for i in items if i["split"] == "heldout"]
    subsets = {"all": items, "train(calibration)": train, "heldout": held}

    R.MATCHERS = {"embed": R.Memo(get_matcher("embed")), "tfidf": R.Memo(get_matcher("tfidf"))}
    claims_cache = {it["id"]: extract_claims(it["text"]) for it in items}
    R.PP_TOL = DEFAULT_PP_TOLERANCE
    cal = json.loads((HERE / "calibration.json").read_text())
    thr = {"MAIN": cal["MAIN"]["threshold"], "B1": cal["B1"]["threshold"]}
    thr_defaults_ok = (abs(DEFAULT_THRESHOLDS["embed"] - thr["MAIN"]) < 1e-9 and
                       abs(DEFAULT_THRESHOLDS["tfidf"] - thr["B1"]) < 1e-9)
    preds = {s: R.run_system(items, s, thr.get(s), claims_cache) for s in ("MAIN", "B1", "B2")}
    idx = {it["id"]: k for k, it in enumerate(items)}

    # how many pp-rule predictions use which yardstick (MAIN)
    # ---- tables --------------------------------------------------------------------------------------
    prev = parse_prev(HERE / "prev_relative" / "results.md")
    rows, table = [], {}
    for gname in ("gold_old", "gold_pp"):
        for system in ("MAIN", "B1", "B2"):
            for sname, sub in subsets.items():
                gold = [it[gname] for it in sub]
                pr = [preds[system][idx[it["id"]]]["pred"] for it in sub]
                m = R.metrics(gold, pr)
                ans = [it for it in sub if it[gname] != "unknown"]
                if system == "B2":
                    m["top1"] = None
                else:
                    ok = sum(1 for it in ans if preds[system][idx[it["id"]]]["top1"] == it["indicator"])
                    m["top1"] = ok / len(ans) if ans else 0.0
                m["n_ans"] = len(ans)
                table[(gname, system, sname)] = m
                rows.append(dict(gold=gname, system=system, split=sname, n=m["n"], n_answerable=len(ans),
                                 indicator_top1=None if m["top1"] is None else round(m["top1"], 4),
                                 verdict_acc=round(m["verdict_acc"], 4), macro_f1=round(m["macro_f1"], 4),
                                 unk_precision=round(m["unk_precision"], 4), unk_recall=round(m["unk_recall"], 4)))
    with open(HERE / "results_pp.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "predictions_pp.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            k = idx[it["id"]]
            f.write(json.dumps({"id": it["id"], "split": it["split"], "kind": it["kind"], "indicator": it["indicator"],
                                "is_pct": it["is_pct"], "gold_old": it["gold_old"], "gold_pp": it["gold_pp"],
                                "MAIN": preds["MAIN"][k]["pred"], "B1": preds["B1"][k]["pred"],
                                "B2": preds["B2"][k]["pred"], "text": it["text"],
                                "MAIN_reason": preds["MAIN"][k]["reason"]}, ensure_ascii=False) + "\n")

    # confusion matrices MAIN (pp rule) under gold_pp
    def cm_md(gname, system, sub):
        cm = R.confusion([it[gname] for it in sub], [preds[system][idx[it["id"]]]["pred"] for it in sub])
        o = ["| gold \\ pred | consistent | inconsistent | unknown |", "|---|---|---|---|"]
        for g in R.LABELS:
            o.append(f"| {g} | " + " | ".join(str(cm[g][p]) for p in R.LABELS) + " |")
        return o

    # recalibration (information only)
    recal = {}
    for system, grid in (("MAIN", np.arange(0.05, 0.91, 0.01)), ("B1", np.arange(0.0, 0.61, 0.01))):
        gold = [it["gold_pp"] for it in train]
        best = None
        for t in grid:
            res = R.run_system(train, system, float(t), claims_cache)
            m = R.metrics(gold, [r["pred"] for r in res])
            if best is None or m["macro_f1"] > best[1] + 1e-12:
                best = (round(float(t), 2), m["macro_f1"])
        recal[system] = best

    # kinds where verdict changed between rules (MAIN, same gold_pp): which predictions differ from the old run
    prev_pred = {}
    for l in open(HERE / "prev_relative" / "predictions.jsonl", encoding="utf-8"):
        d = json.loads(l)
        prev_pred[d["id"]] = d["MAIN"]
    flips = Counter()
    for it in items:
        a, b = prev_pred[it["id"]], preds["MAIN"][idx[it["id"]]]["pred"]
        if a != b:
            flips[(it["kind"], a, b)] += 1

    L = []
    L.append("# numbercheck evaluation: percentage-point (pp) rule vs the previous relative rule\n")
    L.append(f"Generated by `eval/run_eval_pp.py` from the unchanged `eval/testset.jsonl` ({len(items)} claims: {len(train)} train / "
             f"{len(held)} held-out).  Synthetic, templated claims.  Share (%) indicators are judged by |claimed - official| <= "
             f"{DEFAULT_PP_TOLERANCE:g} pp; other indicators keep the 5% relative rule.  Match-confidence thresholds unchanged "
             f"(MAIN {thr['MAIN']:.2f}, B1 {thr['B1']:.2f}; equal to verify.DEFAULT_THRESHOLDS: {'yes' if thr_defaults_ok else 'NO'}).\n")
    n_pct = sum(it["is_pct"] for it in items)
    L.append(f"## Which gold labels change\n")
    L.append(f"Of {sum(1 for it in items if it['label'] != 'unknown')} answerable claims, {n_pct} are about a share (%) indicator "
             f"(IT.NET.USER.ZS, SL.UEM.TOTL.ZS, SP.URB.TOTL.IN.ZS, EG.ELC.ACCS.ZS, SE.ADT.LITR.ZS, SH.H2O.BASW.ZS).  "
             f"`gold_old` = label made with the 5% relative rule (as in `results.md`); `gold_pp` = label re-derived from the stored official "
             f"value and the claimed number with the 2 pp rule (no call to check_claim).  Unknown claims keep their label.\n")
    L.append("| kind | share-indicator claims | gold changed | direction |")
    L.append("|---|---|---|---|")
    for kd in sorted(kinds_n):
        if kinds_n[kd] == 0:
            continue
        ch = {k[1] + " -> " + k[2]: v for k, v in changes.items() if k[0] == kd}
        L.append(f"| {kd} | {kinds_n[kd]} | {sum(ch.values())} | {', '.join(f'{k}: {v}' for k, v in ch.items()) or '-'} |")
    L.append(f"\nTotal gold labels changed: {sum(changes.values())} of {len(items)}.\n")

    L.append("## Result tables: previous (relative rule, old gold) | pp rule scored with the old gold | pp rule scored with the pp gold\n")
    L.append("'Previous' numbers are parsed from `eval/prev_relative/results.md` (a byte-identical copy of the earlier `eval/results.md`; "
             "re-running the old code reproduced that file exactly).  "
             "'pp rule + old gold' answers: what happens if the new rule is scored against labels made with the old rule - differences "
             "there are mostly the labels, not the system.  'pp rule + pp gold' is the fair score for the new rule.\n")
    for sname in SPLITS:
        L.append(f"\n### Split: {sname}\n")
        L.append("| system | version | n | indicator top-1 | verdict accuracy | macro-F1 | unknown precision | unknown recall |")
        L.append("|---|---|---|---|---|---|---|---|")
        for system in ("MAIN", "B1", "B2"):
            p = prev[(sname, system)]
            L.append(f"| {SYS_NAMES[system]} | previous (relative, old gold) | {p['n']} | {p['top1']} | {p['acc']:.3f} | {p['f1']:.3f} | {p['up']:.3f} | {p['ur']:.3f} |")
            for gname, label in (("gold_old", "pp rule, old gold"), ("gold_pp", "pp rule, pp gold")):
                m = table[(gname, system, sname)]
                t1 = "n/a" if m["top1"] is None else f"{m['top1']:.3f} (n={m['n_ans']})"
                L.append(f"| {SYS_NAMES[system]} | {label} | {m['n']} | {t1} | {m['verdict_acc']:.3f} | {m['macro_f1']:.3f} | "
                         f"{m['unk_precision']:.3f} | {m['unk_recall']:.3f} |")
    L.append("\n## Confusion matrices, MAIN with the pp rule (rows = gold, columns = predicted)\n")
    for gname in ("gold_old", "gold_pp"):
        for sname in ("all", "heldout"):
            L.append(f"\n{gname} - {sname}\n")
            L += cm_md(gname, "MAIN", subsets[sname])
    L.append("\n## MAIN predictions that differ between the old run and the pp run\n")
    if flips:
        L.append("| kind | old prediction | pp prediction | count |")
        L.append("|---|---|---|---|")
        for (kd, a, b), v in sorted(flips.items()):
            L.append(f"| {kd} | {a} | {b} | {v} |")
    else:
        L.append("none")
    L.append(f"\n({sum(flips.values())} of {len(items)} predictions differ.)\n")
    L.append("## Threshold recalibration (information only; not applied)\n")
    L.append(f"Grid sweep on the train split with `gold_pp`: MAIN best = {recal['MAIN'][0]:.2f} (macro-F1 {recal['MAIN'][1]:.3f}) vs "
             f"{thr['MAIN']:.2f} in use; B1 best = {recal['B1'][0]:.2f} (macro-F1 {recal['B1'][1]:.3f}) vs {thr['B1']:.2f} in use.  "
             f"Used thresholds stay at the values in `eval/calibration.json`.\n")
    L.append("## Reading the numbers\n")
    L.append("- Measured: see the three row groups above.  The match step (top-1) does not depend on the verdict rule, so it is unchanged.")
    L.append("- Caveat: `gold_pp` is derived by the same author with the same 2 pp line the system uses, so a high score on it only shows "
             "the code applies its own rule consistently, not that 2 pp is the right line.")
    (HERE / "results_pp.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
