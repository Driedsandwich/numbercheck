"""Load World Bank API snapshots (data/wb/) into a flat table.

Source: World Bank Open Data API, CC BY 4.0. Not endorsed by the World Bank.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "wb"

# World Bank entities that are regions / income groups / other aggregates.
# (The snapshot has no explicit flag, so this list was built from the entity
# list in the snapshot itself; real countries such as XK, ZA, ZM, ZW are not in it.)
AGGREGATE_IDS = frozenset(
    "1A 1W 4E 7E 8S B8 EU F2 OE S1 S2 S3 S4 T2 T3 T4 T5 T6 T7 V1 V2 V3 V4 "
    "XC XD XE XF XG XH XI XJ XL XM XN XO XP XQ XT XU XY Z4 Z7 ZF ZG ZH ZI ZJ ZQ ZT".split()
)


@dataclass(frozen=True)
class Indicator:
    id: str
    name: str
    source_note: str
    unit_text: str   # unit string from the API (usually empty)
    unit_kind: str   # derived: years | percent | usd | per_1000 | births_per_woman | count


@dataclass(frozen=True)
class Row:
    indicator_id: str
    indicator_name: str
    source_note: str
    unit: str
    country: str
    country_id: str
    iso3: str
    year: int
    value: Optional[float]
    is_aggregate: bool


def unit_kind_for(ind_id: str, name: str) -> str:
    n = name.lower()
    if "current us$" in n:
        return "usd"
    if "per 1,000" in n:
        return "per_1000"
    if "births per woman" in n:
        return "births_per_woman"
    if "(years)" in n:
        return "years"
    if "%" in n:
        return "percent"
    return "count"


class Dataset:
    """Table of observations plus lookup helpers.

    This is the default "series store" (World Bank snapshots).  Any object with the same attributes/methods can be
    plugged into `check_claim(dataset=...)` and `get_matcher(method, dataset)`; see numbercheck/series.py
    (`TSVerStore` reads the TSVer / Our World in Data time series that way).
    Required: `store_id`, `indicators`, `entities` (keyed by World Bank country id, as produced by the claim
    extractor), `get`, `latest`, `years`, `year_range`, `source_url`.
    """
    store_id = "wb"
    SOURCE_URL = "https://data.worldbank.org/indicator/{id}"

    def source_url(self, indicator_id: str) -> str:
        return self.SOURCE_URL.format(id=indicator_id)

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.indicators: Dict[str, Indicator] = {}
        self.rows: List[Row] = []
        # (indicator, country_id) -> {year: value or None}
        self._series: Dict[Tuple[str, str], Dict[int, Optional[float]]] = {}
        # country_id -> (name, iso3, is_aggregate)
        self.entities: Dict[str, Tuple[str, str, bool]] = {}
        self._load()

    def _load(self) -> None:
        for meta_path in sorted(self.data_dir.glob("meta_*.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))[1][0]
            iid = meta["id"]
            self.indicators[iid] = Indicator(
                iid, meta["name"], (meta.get("sourceNote") or "").strip(),
                meta.get("unit") or "", unit_kind_for(iid, meta["name"]),
            )
        for iid, ind in self.indicators.items():
            path = self.data_dir / f"{iid}.json"
            if not path.exists():
                continue
            for r in json.loads(path.read_text(encoding="utf-8"))[1]:
                cid = r["country"]["id"]
                agg = cid in AGGREGATE_IDS
                self.entities[cid] = (r["country"]["value"], r.get("countryiso3code") or "", agg)
                year = int(r["date"])
                val = r["value"]
                self.rows.append(Row(iid, ind.name, ind.source_note, ind.unit_text,
                                     r["country"]["value"], cid, r.get("countryiso3code") or "",
                                     year, val, agg))
                self._series.setdefault((iid, cid), {})[year] = val

    # ---- lookups -----------------------------------------------------
    def get(self, indicator_id: str, country_id: str, year: int) -> Optional[float]:
        return self._series.get((indicator_id, country_id), {}).get(year)

    def years(self, indicator_id: str, country_id: str) -> Dict[int, Optional[float]]:
        return self._series.get((indicator_id, country_id), {})

    def latest(self, indicator_id: str, country_id: str, max_year: Optional[int] = None) -> Optional[Tuple[int, float]]:
        """Latest non-missing (year, value); with `max_year`, the latest one in or before that year."""
        s = self._series.get((indicator_id, country_id), {})
        ys = [y for y, v in s.items() if v is not None and (max_year is None or y <= max_year)]
        if not ys:
            return None
        y = max(ys)
        return y, s[y]  # type: ignore[return-value]

    def countries(self, include_aggregates: bool = False) -> List[str]:
        return sorted(c for c, (_, _, a) in self.entities.items() if include_aggregates or not a)

    def year_range(self) -> Tuple[int, int]:
        ys = [r.year for r in self.rows]
        return min(ys), max(ys)

    def to_dataframe_rows(self) -> List[dict]:
        """Rows as plain dicts (no pandas dependency)."""
        return [r.__dict__ for r in self.rows]


@lru_cache(maxsize=1)
def load_dataset(data_dir: str | None = None) -> Dataset:
    return Dataset(Path(data_dir) if data_dir else DATA_DIR)
