"""Pluggable series stores.

`check_claim(claim, dataset=store, matcher=get_matcher(method, store))` works with any object that looks like
`numbercheck.data.Dataset` (attributes `store_id`, `indicators`, `entities`; methods `get`, `latest`, `years`,
`year_range`, `source_url`).  `entities` must be keyed by the World Bank country id that the claim extractor
returns (`claim.country_id`), so the extractor does not change per store.

`TSVerStore` reads the time series of the TSVer benchmark (Strong & Vlachos, EMNLP 2025; CC BY-SA 4.0;
series from Our World in Data, CC BY 4.0): `data/tsver/data/time_series/{metadata.json, csv/*.csv}`.
Each CSV is wide: first column `Date` (a year), then one column per OWID country code (ISO3, `OWID_WRL` = World).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

from .data import AGGREGATE_IDS, DATA_DIR, Dataset, Indicator

TSVER_DIR = Path(__file__).resolve().parent.parent / "data" / "tsver" / "data" / "time_series"

# OWID codes that are not plain ISO3 -> World Bank ids used by the extractor
_OWID_SPECIAL = {"OWID_WRL": "1W", "OWID_KOS": "XK"}


def tsver_unit_kind(unit: str) -> str:
    """Map the TSVer metadata `unit` string to the unit kinds used by verify.UNIT_COMPAT.  Anything else -> 'other'
    (such a series can still be matched by name, but a claim with a unit such as % or $ will not be compared with it)."""
    u = (unit or "").strip().lower()
    if u.startswith("%") or "annual %" in u or u in ("% of gdp", "% of gni"):
        return "percent"
    if u in ("people", "persons"):
        return "count"
    if u == "years":
        return "years"
    if "us$" in u or "international" in u and "$" in u or u == "usd":
        return "usd"
    if u == "live births per woman":
        return "births_per_woman"
    return "other"


def _wb_iso3_to_id() -> Dict[str, Tuple[str, str]]:
    """ISO3 -> (World Bank id, name) from the bundled World Bank snapshot (country list only)."""
    from .data import load_dataset
    ds = load_dataset()
    return {iso: (cid, name) for cid, (name, iso, agg) in ds.entities.items() if iso}


class TSVerStore(Dataset):
    """TSVer time series as a series store.  Indicator id = CSV file stem; name = title; source note = description."""
    store_id = "tsver"

    def source_url(self, indicator_id: str) -> str:
        # file inside the TSVer repository (the OWID chart URL is not stored in the data, so none is invented)
        return f"tsver:data/time_series/csv/{indicator_id}.csv"

    def __init__(self, data_dir: Path = TSVER_DIR, max_year: Optional[int] = 2025):
        """`max_year`: ignore later year rows (a few OWID series contain projections, e.g. up to 2100; the 2025 default was chosen after looking at the series end years)."""
        self.max_year = max_year
        self.data_dir = Path(data_dir)
        self.indicators: Dict[str, Indicator] = {}
        self.rows = []                     # not filled (millions of cells); year_range is tracked separately
        self._series = {}
        self.entities: Dict[str, Tuple[str, str, bool]] = {}
        self._ymin: Optional[int] = None
        self._ymax: Optional[int] = None
        self.unmapped_codes: Dict[str, int] = {}
        self._load_tsver()

    def _load(self) -> None:               # Dataset.__init__ is not used
        raise NotImplementedError

    def _load_tsver(self) -> None:
        iso_map = _wb_iso3_to_id()
        meta = json.loads((self.data_dir / "metadata.json").read_text(encoding="utf-8"))
        for m in meta:
            iid = Path(m["filename"]).stem
            self.indicators[iid] = Indicator(iid, m["title"], (m.get("description") or "").strip(),
                                             m.get("unit") or "", tsver_unit_kind(m.get("unit") or ""))
        for iid in self.indicators:
            path = self.data_dir / "csv" / f"{iid}.csv"
            if not path.exists():
                continue
            with open(path, newline="", encoding="utf-8") as f:
                rd = csv.reader(f)
                header = next(rd)
                cols = []
                for j, code in enumerate(header[1:], start=1):
                    if code in _OWID_SPECIAL:
                        wbid = _OWID_SPECIAL[code]
                        name = "World" if code == "OWID_WRL" else "Kosovo"
                        cols.append((j, wbid, name, code))
                    elif code in iso_map:
                        wbid, name = iso_map[code]
                        cols.append((j, wbid, name, code))
                    else:
                        self.unmapped_codes[code] = self.unmapped_codes.get(code, 0) + 1
                for _, wbid, name, code in cols:
                    self.entities.setdefault(wbid, (name, code, wbid in AGGREGATE_IDS))
                for row in rd:
                    if not row or not re.fullmatch(r"-?\d+", row[0].strip()):
                        continue
                    year = int(row[0])
                    if self.max_year is not None and year > self.max_year:
                        continue
                    self._ymin = year if self._ymin is None else min(self._ymin, year)
                    self._ymax = year if self._ymax is None else max(self._ymax, year)
                    for j, wbid, _, _ in cols:
                        cell = row[j].strip() if j < len(row) else ""
                        if cell != "":
                            try:
                                self._series.setdefault((iid, wbid), {})[year] = float(cell)
                            except ValueError:
                                pass

    def year_range(self) -> Tuple[int, int]:
        return (self._ymin, self._ymax)


_STORES: Dict[str, Dataset] = {}


def get_store(name: str = "wb") -> Dataset:
    """'wb' = World Bank snapshot (default), 'tsver' = TSVer time series."""
    if name not in _STORES:
        if name == "wb":
            from .data import load_dataset
            _STORES[name] = load_dataset()
        elif name == "tsver":
            _STORES[name] = TSVerStore()
        else:
            raise ValueError(f"unknown series store {name!r} (use 'wb' or 'tsver')")
    return _STORES[name]
