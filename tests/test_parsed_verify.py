"""check_parsed on the tiny snapshot: JP T.YRS 2018=0, 2019=80, 2020=100 (2021 missing); World 2020=50."""
import pytest

from numbercheck.llm_parse import Parsed
from numbercheck.verify import check_claim, check_parsed

from conftest import StubMatcher

M = StubMatcher("T.YRS", "Test years (years)", 0.9)


def chk(ds, **kw):
    kw.setdefault("metric", "test years")
    kw.setdefault("country", "Japan")
    return check_parsed(Parsed(**kw), dataset=ds, matcher=M)


# ---- level -----------------------------------------------------------------
def test_level_eq_same_as_check_claim(tiny_ds):
    v = chk(tiny_ds, kind="level", value=104.0, unit="years", comparator="eq", year=2020)
    assert v.status == "consistent" and v.official_value == 100.0
    assert chk(tiny_ds, kind="level", value=106.0, unit="years", year=2020).status == "inconsistent"


@pytest.mark.parametrize("cmp,value,status", [("gt", 90, "consistent"), ("gt", 100, "inconsistent"), ("ge", 100, "consistent"),
                                              ("lt", 110, "consistent"), ("lt", 100, "inconsistent"), ("le", 100, "consistent"),
                                              ("gt", 104, "inconsistent")])   # strict: no tolerance
def test_level_inequalities(tiny_ds, cmp, value, status):
    assert chk(tiny_ds, kind="level", value=value, unit="years", comparator=cmp, year=2020).status == status


def test_level_without_year_uses_latest_and_span_is_unknown(tiny_ds):
    v = chk(tiny_ds, kind="level", value=100.0, unit="years", comparator="approx")
    assert v.status == "consistent" and v.official_year == 2020
    assert chk(tiny_ds, kind="level", value=90.0, year=2019, year_end=2020).status == "unknown"


def test_relative_year(tiny_ds):
    v = chk(tiny_ds, kind="level", value=80.0, unit="years", years_ago=1)
    assert v.status == "unknown"
    v = check_parsed(Parsed(kind="level", country="Japan", metric="m", value=80.0, unit="years", years_ago=1), dataset=tiny_ds,
                     matcher=M, claim_year=2020)
    assert v.status == "consistent" and v.official_year == 2019


# ---- change ----------------------------------------------------------------
@pytest.mark.parametrize("ct,value,status", [("absolute", 20, "consistent"), ("absolute", 21, "consistent"),
                                             ("absolute", 30, "inconsistent"), ("percent", 25, "consistent"),
                                             ("percent", 26.5, "consistent"), ("percent", 28, "inconsistent"),
                                             ("factor", 1.25, "consistent"), ("factor", 2, "inconsistent")])
def test_change_kinds(tiny_ds, ct, value, status):
    v = chk(tiny_ds, kind="change", value=value, change_type=ct, unit="years" if ct == "absolute" else None,
            comparator="eq", start=2019, end=2020)
    assert v.status == status, v.reason


def test_change_direction_and_defaults(tiny_ds):
    assert chk(tiny_ds, kind="change", value=25, change_type="percent", direction="down", start=2019, end=2020).status == "inconsistent"
    assert chk(tiny_ds, kind="change", value=25, change_type="percent", direction="up", start=2019).status == "consistent"   # end -> latest (2020)
    assert chk(tiny_ds, kind="change", value=25, change_type="percent", direction="up", span_years=1).status == "consistent"
    assert chk(tiny_ds, kind="change", value=25, change_type="percent", direction="up").status == "unknown"            # no start
    assert chk(tiny_ds, kind="change", value=25, change_type="percent", start=2018, end=2020).status == "unknown"      # 2018 = 0 -> undefined
    assert chk(tiny_ds, kind="change", value=None, change_type="percent", start=2019, end=2020).status == "unknown"
    assert chk(tiny_ds, kind="change", value=10, start=2019, end=2020).status == "unknown"                              # change_type missing


def test_change_comparator_is_strict_on_magnitude(tiny_ds):
    assert chk(tiny_ds, kind="change", value=10, change_type="absolute", unit="years", comparator="gt", start=2019, end=2020).status == "consistent"
    assert chk(tiny_ds, kind="change", value=20, change_type="absolute", unit="years", comparator="gt", start=2019, end=2020).status == "inconsistent"


def test_change_unit_must_fit_series(tiny_ds):
    # an absolute change in "people" must not be checked against a years series
    v = chk(tiny_ds, kind="change", value=20, change_type="absolute", unit="people", start=2019, end=2020)
    assert v.status == "unknown" and "does not fit" in v.reason


# ---- compare ---------------------------------------------------------------
@pytest.mark.parametrize("kw,status", [(dict(relation="gt"), "consistent"), (dict(relation="lt"), "inconsistent"),
                                       (dict(relation="ratio", value=2.0, comparator="eq"), "consistent"),
                                       (dict(relation="ratio", value=3.0, comparator="eq"), "inconsistent"),
                                       (dict(relation="ratio", value=1.5, comparator="gt"), "consistent"),
                                       (dict(relation="pct_more", value=100.0, comparator="eq"), "consistent"),
                                       (dict(relation="pct_less", value=50.0, comparator="eq"), "inconsistent")])
def test_compare_two_countries(tiny_ds, kw, status):
    v = chk(tiny_ds, kind="compare", other_country="World", year=2020, **kw)
    assert v.status == status, v.reason


def test_compare_two_times_and_missing_pieces(tiny_ds):
    assert chk(tiny_ds, kind="compare", relation="gt", year=2020, other_year=2019).status == "consistent"
    assert chk(tiny_ds, kind="compare", relation="gt", year=2020).status == "unknown"             # other time = latest = 2020: identical
    assert chk(tiny_ds, kind="compare", year=2020, other_year=2019).status == "unknown"            # no relation
    assert chk(tiny_ds, kind="compare", relation="gt").status == "unknown"                        # no times
    assert chk(tiny_ds, kind="compare", relation="gt", other_country="Atlantis", year=2020).status == "unknown"


def test_unknown_paths(tiny_ds):
    assert chk(tiny_ds, kind="other").status == "unknown"
    assert chk(tiny_ds, kind="level", country=None, value=1.0).status == "unknown"
    assert chk(tiny_ds, kind="level", country="Atlantis", value=1.0).status == "unknown"
    assert chk(tiny_ds, kind="level", value=1.0, metric="").status == "unknown"
    assert chk(tiny_ds, kind="level", value=None).status == "unknown"
