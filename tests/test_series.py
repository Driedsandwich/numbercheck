"""Pluggable series stores: TSVerStore on a tiny TSVer-shaped folder, as-of year, store-keyed matcher cache."""
import json

import pytest

from numbercheck.extract import Claim
from numbercheck.match import TfidfMatcher, get_matcher
from numbercheck.series import TSVerStore, tsver_unit_kind
from numbercheck.verify import check_claim


@pytest.fixture()
def tsver_dir(tmp_path):
    (tmp_path / "csv").mkdir()
    meta = [
        {"filename": "internet-use.csv", "title": "Share of the population using the Internet",
         "description": "Individuals who used the Internet in the last 3 months.", "unit": "%"},
        {"filename": "coal-output.csv", "title": "Coal production", "description": "Coal produced per year.", "unit": "tonnes"},
        {"filename": "ancient.csv", "title": "Ancient population", "description": "Old.", "unit": "people"},
    ]
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    # NOR + OWID_WRL + one code that the World Bank list does not know ("XYZ"); 2100 is a projection column
    (tmp_path / "csv" / "internet-use.csv").write_text(
        "Date,NOR,OWID_WRL,XYZ\n2018,96.0,50.0,1.0\n2019,98.0,53.0,2.0\n2022,99.0,,3.0\n2100,100.0,100.0,100.0\n")
    (tmp_path / "csv" / "coal-output.csv").write_text("Date,NOR\n2019,10.0\n2020,20.0\n")
    (tmp_path / "csv" / "ancient.csv").write_text("Date,NOR\n-10000,5\n1,6\n")
    return tmp_path


def claim(value, year, unit="percent"):
    return Claim(raw="x", value=value, unit=unit, scale=None, country="Norway", country_id="NO", year=year,
                 metric="people using the internet")


def test_unit_kinds():
    assert tsver_unit_kind("%") == "percent" and tsver_unit_kind("% of GDP") == "percent" and tsver_unit_kind("annual %") == "percent"
    assert tsver_unit_kind("People") == "count" and tsver_unit_kind("years") == "years"
    assert tsver_unit_kind("tonnes") == "other" and tsver_unit_kind("constant 2015 US$") == "usd"


def test_store_loads_and_rekeys_countries(tsver_dir):
    s = TSVerStore(tsver_dir)
    assert set(s.indicators) == {"internet-use", "coal-output", "ancient"}
    assert s.indicators["internet-use"].unit_kind == "percent"
    assert s.get("internet-use", "NO", 2019) == 98.0             # ISO3 NOR -> World Bank id NO
    assert s.get("internet-use", "1W", 2018) == 50.0            # OWID_WRL -> World
    assert s.get("internet-use", "NO", 2100) is None            # projections dropped (max_year 2025)
    assert s.get("internet-use", "1W", 2022) is None            # empty cell
    assert s.year_range() == (-10000, 2022)      # 2100 dropped
    assert s.unmapped_codes.get("XYZ") == 1
    assert s.store_id == "tsver" and "internet-use" in s.source_url("internet-use")


def test_check_claim_on_tsver_store_uses_pp_and_store_url(tsver_dir):
    s = TSVerStore(tsver_dir)
    m = TfidfMatcher(s)
    v = check_claim(claim(95.0, 2019), dataset=s, matcher=m, threshold=0.0)
    assert v.indicator_id == "internet-use" and v.status == "inconsistent" and v.threshold_kind == "pp"
    assert v.difference_pp == pytest.approx(3.0)
    assert v.source_url.startswith("tsver:") and "worldbank" not in v.source_url
    assert check_claim(claim(97.0, 2019), dataset=s, matcher=m, threshold=0.0).status == "consistent"


def test_latest_and_as_of_year(tsver_dir):
    s = TSVerStore(tsver_dir)
    m = TfidfMatcher(s)
    assert s.latest("internet-use", "NO") == (2022, 99.0)
    assert s.latest("internet-use", "NO", 2019) == (2019, 98.0)
    assert s.latest("internet-use", "NO", 2017) is None
    v = check_claim(claim(99.0, None), dataset=s, matcher=m, threshold=0.0)
    assert v.official_year == 2022 and v.status == "consistent"
    v = check_claim(claim(96.0, None), dataset=s, matcher=m, threshold=0.0, as_of_year=2018)
    assert v.official_year == 2018 and v.status == "consistent" and "up to 2018" in v.reason
    v = check_claim(claim(96.0, None), dataset=s, matcher=m, threshold=0.0, as_of_year=2010)
    assert v.status == "unknown"


def test_matcher_cache_is_keyed_by_store(tsver_dir):
    s = TSVerStore(tsver_dir)
    m_tsver = get_matcher("tfidf", s)
    m_wb = get_matcher("tfidf")
    assert m_tsver is not m_wb and get_matcher("tfidf", s) is m_tsver
    assert "internet-use" in m_tsver.ids and "internet-use" not in m_wb.ids


def test_cli_store_option_uses_tsver_series():
    """--store tsver reads the real TSVer folder if present (skipped otherwise)."""
    from pathlib import Path
    import numbercheck.series as S
    if not (S.TSVER_DIR / "metadata.json").exists():
        pytest.skip("data/tsver not present")
    from numbercheck.cli import check_text_json
    out = check_text_json("In 2019, 99% of people in Norway had access to electricity.", method="tfidf", store="tsver")
    assert out[0]["status"] == "consistent" and out[0]["indicator_id"] == "access-to-electricity"
    assert out[0]["source_url"].startswith("tsver:") and out[0]["threshold_kind"] == "pp"
