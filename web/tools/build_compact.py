"""Build data/wb_compact.json from the World Bank snapshot of the Python numbercheck (read only).

usage: python3 -I tools/build_compact.py [SRC_DIR] [OUT_DIR]
  SRC_DIR  the Python numbercheck folder (has data/wb/ and numbercheck/)   default: ../x324_b_numbercheck
  OUT_DIR  where wb_compact.json (+ wb_compact.json.gz, build_info.json) go  default: ./data

Shape of wb_compact.json
  indicators[id] = {name, note, unit_text, unit_kind, is_share, url}
      note      = the World Bank source note (used for the embedding text "name. note" and for `definition`)
      is_share  = true when the indicator is a share in % (judged by percentage points)
  entities[key]  = {id, iso3, name, agg, y0, ...}   key = ISO3, or the World Bank 2-letter id for the 5 aggregates
                    that have no ISO3 in the snapshot
  series[indicator][key] = [first_year, v, v, ...]   consecutive years, null = missing; trimmed to the first/last value
  countryPatterns = ordered list of [pattern_text, entity_key|null, canonical_name, case_sensitive]
      the exact alias table of the Python extractor (snapshot names + manual aliases + unlisted places),
      already sorted longest-first, so the JS side only has to turn each entry into a regular expression.
Nothing is invented: every number is copied from data/wb/*.json.
"""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "x324_b_numbercheck"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data"

sys.dont_write_bytecode = True              # the source folder is read only: no __pycache__ there
sys.path.insert(0, str(SRC))
from numbercheck.data import Dataset, unit_kind_for     # noqa: E402  (stdlib only)
from numbercheck.extract import CountryTable             # noqa: E402  (stdlib only)

ds = Dataset(SRC / "data" / "wb")
ct = CountryTable(ds.entities)

# --- entities: key by ISO3, fall back to the 2-letter id when ISO3 is empty
def ekey(cid):
    iso3 = ds.entities[cid][1]
    return iso3 if iso3 else cid

keys = {}
for cid in ds.entities:
    k = ekey(cid)
    assert k not in keys, f"duplicate key {k}"
    keys[k] = cid
id2key = {cid: k for k, cid in keys.items()}

entities = {}
for cid, (name, iso3, agg) in ds.entities.items():
    entities[id2key[cid]] = {"id": cid, "iso3": iso3, "name": name, "agg": bool(agg)}

indicators = {}
for iid in sorted(ds.indicators):
    ind = ds.indicators[iid]
    indicators[iid] = {"name": ind.name, "note": ind.source_note, "unit_text": ind.unit_text,
                       "unit_kind": ind.unit_kind, "is_share": ind.unit_kind == "percent",
                       "url": f"https://data.worldbank.org/indicator/{iid}"}
    assert unit_kind_for(iid, ind.name) == ind.unit_kind

# --- series
series = {}
n_obs = n_val = 0
for (iid, cid), ys in ds._series.items():
    n_obs += len(ys)
    pts = {y: v for y, v in ys.items() if v is not None}
    n_val += len(pts)
    if not pts:
        continue
    y0, y1 = min(pts), max(pts)
    series.setdefault(iid, {})[id2key[cid]] = [y0] + [pts.get(y) for y in range(y0, y1 + 1)]

# --- the country alias table, in the exact order of the Python matcher
plain = []
for k in sorted(set(ct.alias) | set(ct.cs_alias), key=lambda k: (-len(k), k)):
    if k in ct.cs_alias:
        cid, canon = ct.cs_alias[k]
        cs = True
    else:
        cid, canon = ct.alias[k]
        cs = False
    plain.append([k, id2key[cid] if cid is not None else None, canon, cs])
assert len(plain) == len(ct._patterns)

yr = ds.year_range()
compact = {
    "version": 1,
    "source": "World Bank Open Data API snapshot (CC BY 4.0). Not endorsed by the World Bank.",
    "year_min": yr[0], "year_max": yr[1],
    "indicators": indicators,
    "entities": entities,
    "series": series,
    "countryPatterns": plain,
}
OUT.mkdir(parents=True, exist_ok=True)
text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
(OUT / "wb_compact.json").write_text(text, encoding="utf-8")
gz = gzip.compress(text.encode("utf-8"), 9, mtime=0)
(OUT / "wb_compact.json.gz").write_bytes(gz)
info = {"json_bytes": len(text.encode("utf-8")), "gz_bytes": len(gz), "indicators": len(indicators),
        "entities": len(entities), "entities_without_iso3": sum(1 for e in entities.values() if not e["iso3"]),
        "observations_incl_missing": n_obs, "observations_with_value": n_val,
        "country_patterns": len(plain), "year_range": list(yr),
        "source_bytes": sum(p.stat().st_size for p in (SRC / "data" / "wb").glob("*.json"))}
(OUT / "build_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
print(json.dumps(info, indent=1))
