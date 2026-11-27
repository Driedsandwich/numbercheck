import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from numbercheck.data import Dataset, load_dataset  # noqa: E402
from numbercheck.match import Candidate, TfidfMatcher  # noqa: E402


@pytest.fixture(scope="session")
def real_ds():
    return load_dataset()


@pytest.fixture(scope="session")
def tfidf(real_ds):
    return TfidfMatcher(real_ds)


class StubMatcher:
    """Matcher that always returns one indicator with a fixed score (no model, no TF-IDF)."""
    method = "stub"

    def __init__(self, indicator_id, name, score=0.9):
        self.c = Candidate(indicator_id, name, score, name + ". definition", "stub")

    def find(self, phrase, k=5):
        return [self.c]


def _write_snapshot(d: Path, iid: str, name: str, rows):
    meta = [{"page": 1}, [{"id": iid, "name": name, "unit": "", "sourceNote": "A test indicator."}]]
    (d / f"meta_{iid}.json").write_text(json.dumps(meta))
    data = [{"page": 1}, [
        {"indicator": {"id": iid, "value": name}, "country": {"id": cid, "value": cname},
         "countryiso3code": iso, "date": str(y), "value": v} for (cid, cname, iso, y, v) in rows]]
    (d / f"{iid}.json").write_text(json.dumps(data))


@pytest.fixture()
def tiny_ds(tmp_path):
    """Three indicators, two entities (one aggregate), with a missing value and a zero value."""
    rows = [("JP", "Japan", "JPN", 2019, 80.0), ("JP", "Japan", "JPN", 2020, 100.0),
            ("JP", "Japan", "JPN", 2021, None), ("JP", "Japan", "JPN", 2018, 0.0),
            ("1W", "World", "WLD", 2020, 50.0)]
    _write_snapshot(tmp_path, "T.YRS", "Test years (years)", rows)
    _write_snapshot(tmp_path, "T.PCT", "Test share (% of population)", [("JP", "Japan", "JPN", 2020, 40.0)])
    _write_snapshot(tmp_path, "T.CNT", "Test count, total", [("JP", "Japan", "JPN", 2020, 100.0)])
    return Dataset(tmp_path)
