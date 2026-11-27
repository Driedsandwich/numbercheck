"""Build a labeled synthetic test set from the World Bank snapshot (fixed seed).

Output: eval/testset.jsonl  (one JSON object per claim sentence)

Kinds
  true            real value (rendered with <=1% rounding error), label "consistent"
  false_value     value changed by +-10%, +-25%, +-50% or x10 (scale error), label "inconsistent"
  false_year      claimed year moved by 3..8 years (value kept), real difference >= 15%, "inconsistent"
  false_country   claimed country swapped (value kept), real difference >= 15%, "inconsistent"
  unk_metric      metric not in the snapshot (dentists, coffee ...)               "unknown"
  unk_country     real country that is not in the snapshot (Taiwan ...)           "unknown"
  unk_year        year outside the snapshot's years                               "unknown"
  unk_null        country/year inside the snapshot but the value is missing        "unknown"

Gold labels come from the construction plus a direct lookup in the table
(never from check_claim).  The held-out split (20%) uses sentence templates,
metric paraphrases and unanswerable-metric phrases that never occur in the rest.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from numbercheck.data import load_dataset  # noqa: E402

SEED = 20261124
N_TRAIN = 760
N_HELD = 190
OUT = Path(__file__).resolve().parent / "testset.jsonl"

# ---- metric paraphrases (train / held-out are disjoint) ---------------------
PHRASES = {
    "SP.DYN.LE00.IN": (["life expectancy", "life expectancy at birth", "average lifespan at birth",
                        "how long people live on average"],
                       ["expected lifespan of a newborn", "average number of years a person lives"]),
    "SP.POP.TOTL": (["population", "total population", "number of people living", "number of inhabitants"],
                    ["headcount of residents", "how many people live"]),
    "SP.URB.TOTL.IN.ZS": (["urban population share", "share of people living in cities", "urbanization rate",
                           "percentage of the population living in urban areas"],
                          ["share of the population in towns and cities", "city-dwelling share of residents"]),
    "NY.GDP.MKTP.CD": (["GDP", "gross domestic product", "total economic output", "size of the economy"],
                       ["national output in dollars", "overall value of goods and services produced"]),
    "NY.GDP.PCAP.CD": (["GDP per capita", "income per person", "average economic output per person"],
                       ["per-capita gross domestic product", "output per head of population"]),
    "SL.UEM.TOTL.ZS": (["unemployment rate", "jobless rate", "share of the labor force without work",
                        "percentage of workers who are unemployed"],
                       ["unemployment level", "share of people out of work"]),
    "IT.NET.USER.ZS": (["internet usage", "share of people using the internet", "internet penetration",
                        "percentage of individuals online"],
                       ["share of residents who go online", "internet user rate"]),
    "EG.ELC.ACCS.ZS": (["access to electricity", "electrification rate", "share of people with electricity",
                        "percentage of the population with power at home"],
                       ["electricity coverage", "share of residents connected to the power grid"]),
    "SH.DYN.MORT": (["under-5 mortality rate", "child mortality", "deaths of children under five",
                     "infant and child death rate"],
                    ["mortality among young children", "child death rate"]),
    "SP.DYN.TFRT.IN": (["fertility rate", "total fertility rate", "average number of children per woman"],
                       ["births per woman", "children a woman has on average"]),
    "SE.ADT.LITR.ZS": (["adult literacy rate", "literacy rate", "share of adults who can read and write",
                        "percentage of adults who are literate"],
                       ["reading and writing ability among adults", "share of grown-ups able to read"]),
    "SH.H2O.BASW.ZS": (["access to basic drinking water", "share of people with basic drinking water",
                        "basic water services coverage", "percentage of the population using safe drinking water"],
                       ["share of residents with clean drinking water", "drinking-water access"]),
}

# ---- unanswerable metrics: (phrase, kind of number) -------------------------
UNK_METRICS_TRAIN = [
    ("number of dentists", "count"), ("coffee consumption", "count"), ("number of airports", "count"),
    ("annual rainfall", "count"), ("obesity rate", "pct"), ("homicide rate", "pct"),
    ("military spending", "usd"), ("number of Nobel laureates", "count"), ("average height of adults", "count"),
    ("carbon dioxide emissions", "count"), ("number of hospital beds", "count"), ("rate of inflation", "pct"),
    ("share of land covered by forest", "pct"), ("number of tourist arrivals", "count"),
    ("number of registered cars", "count"), ("average household size", "count"), ("wheat production", "count"),
    ("number of billionaires", "count"), ("price of a loaf of bread", "usd"), ("number of doctors", "count"),
]
UNK_METRICS_HELD = [
    ("number of universities", "count"), ("beer consumption", "count"), ("suicide rate", "pct"),
    ("number of museums", "count"), ("average annual temperature", "count"), ("public debt", "usd"),
    ("number of nurses", "count"), ("cinema attendance", "count"), ("poverty rate", "pct"),
    ("number of lawyers", "count"), ("tourism receipts", "usd"), ("number of mobile phone subscriptions", "count"),
]
UNLISTED_COUNTRIES = ["Taiwan", "Vatican City", "Western Sahara", "Cook Islands", "Niue", "Anguilla",
                      "Montserrat", "Tokelau", "Falkland Islands", "Saint Helena"]

# ---- sentence templates ------------------------------------------------------
TEMPLATES_TRAIN = {
    "T1": "In {Y}, {M} in {C} was {V}.",
    "T2": "{C}'s {M} stood at {V} in {Y}.",
    "T3": "According to official data, {M} in {C} reached {V} in {Y}.",
    "T4": "The {M} for {C} in {Y} was approximately {V}.",
    "T5": "In {Y}, {C} recorded {M} of {V}.",
    "T6": "{C} had {M} of {V} in {Y}.",
    "T7": "As of {Y}, {M} in {C} is estimated at {V}.",
    "T8": "{M} in {C} was {V} ({Y}).",
    "T9": "Statistics show that {M} in {C} came to {V} in {Y}.",
}
TEMPLATES_TRAIN_NOYEAR = {
    "T10": "{C}'s latest {M} is {V}.",
}
TEMPLATES_HELD = {
    "H1": "By {Y}, {C} had seen its {M} hit {V}.",
    "H2": "{V} was the {M} in {C} in {Y}.",
    "H3": "Reports indicate {C} had a {M} of {V} in {Y}.",
    "H4": "Back in {Y}, the {M} across {C} was put at {V}.",
}
TEMPLATES_HELD_NOYEAR = {
    "H5": "Currently, the {M} in {C} is {V}.",
}


# ---- rendering numbers -------------------------------------------------------
def _sig(x: float, n: int) -> float:
    if x == 0:
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


def render(unit_kind: str, v: float, rng: random.Random):
    """Return (text, numeric value represented by the text)."""
    for d in range(1, 6):
        if unit_kind == "years":
            num = round(v, d if d > 1 else 1)
            txt = f"{num:.{max(1, d)}f} years"
        elif unit_kind == "percent":
            num = round(v, d)
            txt = f"{num:.{d}f}%" if rng.random() < 0.6 else f"{num:.{d}f} percent"
        elif unit_kind == "per_1000":
            num = round(v, d)
            txt = f"{num:.{d}f} per 1,000 live births" if rng.random() < 0.5 else f"{num:.{d}f} deaths per 1,000 live births"
        elif unit_kind == "births_per_woman":
            dd = max(2, d)
            num = round(v, dd)
            txt = f"{num:.{dd}f} births per woman" if rng.random() < 0.5 else f"{num:.{dd}f}"
        elif unit_kind == "usd":
            if v >= 1e12:
                num = round(v / 1e12, d) * 1e12
                txt = f"${num / 1e12:.{d}f} trillion"
            elif v >= 1e9:
                num = round(v / 1e9, d) * 1e9
                txt = f"${num / 1e9:.{d}f} billion"
            elif v >= 1e6:
                num = round(v / 1e6, d) * 1e6
                txt = f"${num / 1e6:.{d}f} million"
            else:
                num = float(round(v))
                txt = f"${int(num):,}"
        else:  # count (population)
            if v >= 1e9:
                num = round(v / 1e9, d + 1) * 1e9
                txt = f"{num / 1e9:.{d + 1}f} billion"
            elif v >= 1e6:
                num = round(v / 1e6, d) * 1e6
                txt = f"{num / 1e6:.{d}f} million"
            else:
                num = float(round(v))
                txt = f"{int(num):,}"
        if v != 0 and abs(num - v) / abs(v) <= 0.01:
            return txt, float(num)
    return txt, float(num)


def rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b else float("inf")


def main() -> None:
    ds = load_dataset()
    rng = random.Random(SEED)
    countries = ds.countries()            # non-aggregates
    ids = sorted(PHRASES)
    ymin, ymax = ds.year_range()
    items = []

    def val(iid, cid, y):
        return ds.get(iid, cid, y)

    def pick_obs(iid):
        """random non-null observation (country, year, value) for an indicator"""
        for _ in range(500):
            cid, y = rng.choice(countries), rng.randint(ymin, ymax)
            v = val(iid, cid, y)
            if v is not None and v > 0:
                return cid, y, v
        raise RuntimeError(iid)

    def make(split, idx):
        held = split == "heldout"
        # kind mixture
        kind = rng.choices(
            ["true", "false_value", "false_year", "false_country", "unk_metric", "unk_country", "unk_year", "unk_null"],
            weights=[33, 16, 9, 8, 14, 6, 7, 7])[0]
        noyear = rng.random() < 0.10 and kind in ("true", "false_value", "false_country", "unk_metric", "unk_country")
        if held:
            tpl_pool = TEMPLATES_HELD_NOYEAR if noyear else TEMPLATES_HELD
        else:
            tpl_pool = TEMPLATES_TRAIN_NOYEAR if noyear else TEMPLATES_TRAIN
        tname = rng.choice(sorted(tpl_pool))
        tpl = tpl_pool[tname]
        rec = dict(split=split, template=tname, kind=kind)

        if kind == "unk_metric":
            phrase, nk = rng.choice(UNK_METRICS_HELD if held else UNK_METRICS_TRAIN)
            cid, y = rng.choice(countries), rng.randint(ymin, ymax)
            if nk == "pct":
                vtxt = f"{rng.uniform(1, 60):.1f}%"
            elif nk == "usd":
                vtxt = f"${rng.randint(2, 900)} billion" if rng.random() < .5 else f"${rng.randint(3, 400):,}"
            else:
                vtxt = f"{rng.randint(1200, 9_000_000):,}"
            rec.update(label="unknown", indicator=None, metric=phrase, country_id=cid, year=None if noyear else y,
                       value_text=vtxt, official_value=None, gold_value=None)
        else:
            iid = rng.choice(ids)
            ind = ds.indicators[iid]
            phrase = rng.choice(PHRASES[iid][1 if held else 0])
            cid, y, v = pick_obs(iid)
            if noyear:
                y, v = ds.latest(iid, cid)
            rec.update(indicator=iid, metric=phrase)
            if kind == "true":
                txt, num = render(ind.unit_kind, v, rng)
                rec.update(label="consistent", country_id=cid, year=None if noyear else y, value_text=txt,
                           official_value=v, gold_value=num)
            elif kind == "false_value":
                for _ in range(20):
                    mode = rng.choice(["+10", "-10", "+25", "-25", "+50", "-50", "x10"])
                    f = {"+10": 1.10, "-10": 0.90, "+25": 1.25, "-25": 0.75, "+50": 1.5, "-50": 0.5, "x10": 10.0}[mode]
                    if ind.unit_kind in ("percent",) and v * f > 100 and f > 1 and mode != "x10":
                        continue
                    break
                txt, num = render(ind.unit_kind, v * f, rng)
                rec.update(label="inconsistent", country_id=cid, year=None if noyear else y, value_text=txt,
                           official_value=v, gold_value=num, mode=mode)
            elif kind == "false_year" and not noyear:
                txt, num = render(ind.unit_kind, v, rng)
                ok = False
                for _ in range(300):
                    cid2, y2 = rng.choice(countries), None
                    dy = rng.choice([-1, 1]) * rng.randint(3, 8)
                    y1 = rng.randint(ymin, ymax)
                    v1 = val(iid, cid2, y1)
                    y2 = y1 + dy
                    if v1 is None or not (ymin <= y2 <= ymax):
                        continue
                    v2 = val(iid, cid2, y2)
                    if v2 is None:
                        continue
                    txt, num = render(ind.unit_kind, v1, rng)   # claim the value of y1 but state y2
                    if rel(num, v2) >= 0.15:
                        ok = True
                        cid, y, v = cid2, y2, v2
                        break
                if not ok:
                    return None
                rec.update(label="inconsistent", country_id=cid, year=y, value_text=txt, official_value=v,
                           gold_value=num, mode=f"year{dy:+d}")
            elif kind == "false_country":
                ok = False
                txt, num = render(ind.unit_kind, v, rng)
                for _ in range(300):
                    cid2 = rng.choice(countries)
                    yy = y
                    v2 = ds.get(iid, cid2, yy)
                    if cid2 == cid or v2 is None:
                        continue
                    if rel(num, v2) >= 0.15:
                        ok = True
                        break
                if not ok:
                    return None
                # claim cid's value, stated for cid2
                if noyear:
                    lat = ds.latest(iid, cid2)
                    if lat is None or rel(num, lat[1]) < 0.15:
                        return None
                    v2 = lat[1]
                rec.update(label="inconsistent", country_id=cid2, year=None if noyear else y, value_text=txt,
                           official_value=v2, gold_value=num, mode="country_swap")
            elif kind == "unk_country":
                txt, num = render(ind.unit_kind, v, rng)
                rec.update(label="unknown", country_id=None, year=None if noyear else y, value_text=txt,
                           official_value=None, gold_value=num, country_name=rng.choice(UNLISTED_COUNTRIES))
            elif kind == "unk_year":
                y2 = rng.choice(list(range(1950, ymin)) + list(range(ymax + 1, ymax + 18)))
                txt, num = render(ind.unit_kind, v, rng)
                rec.update(label="unknown", country_id=cid, year=y2, value_text=txt, official_value=None, gold_value=num)
            elif kind == "unk_null":
                nulls = [(c, yy) for c in rng.sample(countries, 60) for yy in range(ymin, ymax + 1)
                         if ds.get(iid, c, yy) is None]
                if not nulls:
                    return None
                c2, y2 = rng.choice(nulls)
                # use a neighbouring real value of the same country if any, else a typical value
                near = [x for x in ds.years(iid, c2).values() if x is not None]
                base = rng.choice(near) if near else v
                txt, num = render(ind.unit_kind, base, rng)
                rec.update(label="unknown", country_id=c2, year=y2, value_text=txt, official_value=None, gold_value=num)
            else:
                return None
        # sentence
        cname = rec.pop("country_name", None) or ds.entities[rec["country_id"]][0]
        # surface form of the country: use a common alias when one exists
        surface = SURFACE.get(cname, cname)
        rec["country"] = cname
        rec["text"] = tpl.format(M=rec["metric"], C=surface, Y=rec["year"], V=rec["value_text"])
        # sentence-initial lower-case fix (e.g. a template that starts with {M})
        rec["text"] = rec["text"][0].upper() + rec["text"][1:]
        rec["id"] = f"{split[0]}{idx:04d}"
        return rec

    # country names a writer would actually use
    global SURFACE
    SURFACE = {"Egypt, Arab Rep.": "Egypt", "Korea, Rep.": "South Korea", "Russian Federation": "Russia",
               "Iran, Islamic Rep.": "Iran", "Viet Nam": "Vietnam", "Turkiye": "Turkey", "Venezuela, RB": "Venezuela",
               "Czechia": "Czech Republic", "Bahamas, The": "the Bahamas", "Gambia, The": "the Gambia",
               "Congo, Dem. Rep.": "the Democratic Republic of the Congo", "Congo, Rep.": "the Republic of the Congo",
               "Yemen, Rep.": "Yemen", "Syrian Arab Republic": "Syria", "Lao PDR": "Laos",
               "Kyrgyz Republic": "Kyrgyzstan", "Slovak Republic": "Slovakia", "Somalia, Fed. Rep.": "Somalia",
               "Korea, Dem. People's Rep.": "North Korea", "Micronesia, Fed. Sts.": "Micronesia",
               "Hong Kong SAR, China": "Hong Kong", "Macao SAR, China": "Macau", "Brunei Darussalam": "Brunei",
               "Cote d'Ivoire": "Ivory Coast", "Cabo Verde": "Cape Verde", "St. Lucia": "Saint Lucia",
               "St. Kitts and Nevis": "Saint Kitts and Nevis", "Puerto Rico (US)": "Puerto Rico",
               "Virgin Islands (U.S.)": "the US Virgin Islands", "West Bank and Gaza": "the Palestinian territories",
               "Sint Maarten (Dutch part)": "Sint Maarten", "St. Martin (French part)": "Saint Martin",
               "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines", "Naoero": "Nauru",
               "United States": "the United States", "United Kingdom": "the United Kingdom",
               "United Arab Emirates": "the United Arab Emirates", "Netherlands": "the Netherlands",
               "Philippines": "the Philippines", "Central African Republic": "the Central African Republic",
               "Dominican Republic": "the Dominican Republic", "Marshall Islands": "the Marshall Islands",
               "Solomon Islands": "the Solomon Islands", "Seychelles": "Seychelles"}

    for split, n in (("train", N_TRAIN), ("heldout", N_HELD)):
        k = 0
        idx = 0
        while k < n:
            idx += 1
            rec = make(split, idx)
            if rec is None:
                continue
            items.append(rec)
            k += 1

    with open(OUT, "w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"wrote {len(items)} claims to {OUT}")
    print("split:", dict(Counter(r["split"] for r in items)))
    print("label:", dict(Counter(r["label"] for r in items)))
    print("kind:", dict(Counter(r["kind"] for r in items)))
    print("templates:", sorted(Counter(r["template"] for r in items).items()))


if __name__ == "__main__":
    main()
