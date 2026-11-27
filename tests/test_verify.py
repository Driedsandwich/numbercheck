import pytest

from numbercheck.extract import Claim, extract_claims
from numbercheck.verify import check_claim, is_within, relative_difference, unit_compatible

from conftest import StubMatcher


def claim(value, year=2020, unit="years", scale=None, country="Japan", cid="JP", metric="test years"):
    return Claim(raw="x", value=value, unit=unit, scale=scale, country=country, country_id=cid, year=year, metric=metric)


def chk(c, ds, tol=0.05, iid="T.YRS", name="Test years (years)", score=0.9, thr=None):
    return check_claim(c, tolerance=tol, threshold=thr, dataset=ds, matcher=StubMatcher(iid, name, score))


# ---- tolerance boundaries (official value 100 in 2020) ------------------------
@pytest.mark.parametrize("claimed,status", [
    (100.0, "consistent"), (105.0, "consistent"), (95.0, "consistent"),      # exactly on the 5% boundary
    (105.01, "inconsistent"), (94.99, "inconsistent"), (110.0, "inconsistent"), (0.0, "inconsistent"),
])
def test_default_tolerance_boundary(tiny_ds, claimed, status):
    assert chk(claim(claimed), tiny_ds).status == status


def test_configurable_tolerance(tiny_ds):
    assert chk(claim(108.0), tiny_ds, tol=0.10).status == "consistent"
    assert chk(claim(101.5), tiny_ds, tol=0.01).status == "inconsistent"
    assert chk(claim(101.0), tiny_ds, tol=0.01).status == "consistent"


def test_verdict_fields(tiny_ds):
    v = chk(claim(104.0), tiny_ds)
    assert (v.official_value, v.official_year, v.indicator_id) == (100.0, 2020, "T.YRS")
    assert v.relative_difference == pytest.approx(0.04)
    assert v.source_url == "https://data.worldbank.org/indicator/T.YRS"
    assert v.definition and v.reason


def test_relative_difference_and_is_within():
    assert relative_difference(105, 100) == pytest.approx(0.05)
    assert relative_difference(0, 0) == 0.0 and relative_difference(1, 0) is None
    assert is_within(0.05, 0.05) and not is_within(0.0500001, 0.05)


def test_official_value_zero(tiny_ds):
    assert chk(claim(0.0, year=2018), tiny_ds).status == "consistent"
    v = chk(claim(1.0, year=2018), tiny_ds)
    assert v.status == "inconsistent" and v.relative_difference is None


# ---- scale conversion --------------------------------------------------------------
def test_scale_is_converted_before_comparison(tiny_ds):
    c = claim(0.1, unit=None, scale="thousand")          # 0.1 thousand = 100
    assert chk(c, tiny_ds, iid="T.CNT", name="Test count, total").status == "consistent"
    c = claim(1.0, unit=None, scale="thousand")           # 1000 vs 100 -> inconsistent
    assert chk(c, tiny_ds, iid="T.CNT", name="Test count, total").status == "inconsistent"


def test_unit_compatibility():
    assert unit_compatible(claim(1, unit="percent"), "percent")
    assert not unit_compatible(claim(1, unit="percent"), "years")
    assert unit_compatible(claim(1, unit=None, scale="billion"), "count")
    assert unit_compatible(claim(1, unit=None, scale="billion"), "usd")
    assert not unit_compatible(claim(1, unit=None, scale="billion"), "percent")
    assert unit_compatible(claim(1, unit=None), "years")


# ---- unknown handling -----------------------------------------------------------------
def test_unknown_no_country(tiny_ds):
    c = claim(100, country=None, cid=None)
    v = chk(c, tiny_ds)
    assert v.status == "unknown" and "no country" in v.reason


def test_unknown_country_not_in_snapshot(tiny_ds):
    v = chk(claim(100, country="Taiwan", cid=None), tiny_ds)
    assert v.status == "unknown" and "not in the statistics snapshot" in v.reason


def test_unknown_year_outside_data(tiny_ds):
    v = chk(claim(100, year=1950), tiny_ds)
    assert v.status == "unknown" and "no value" in v.reason


def test_unknown_missing_value_for_year(tiny_ds):
    v = chk(claim(100, year=2021), tiny_ds)           # 2021 is null in the snapshot
    assert v.status == "unknown" and "no value" in v.reason and v.indicator_id == "T.YRS"


def test_unknown_low_confidence_match(tiny_ds):
    v = chk(claim(100), tiny_ds, score=0.2, thr=0.38)
    assert v.status == "unknown" and "enough confidence" in v.reason


def test_confident_match_at_threshold(tiny_ds):
    assert chk(claim(100), tiny_ds, score=0.38, thr=0.38).status == "consistent"


def test_unknown_unit_mismatch(tiny_ds):
    v = chk(claim(100, unit="percent"), tiny_ds)
    assert v.status == "unknown" and "unit" in v.reason


def test_unknown_empty_metric(tiny_ds):
    assert chk(claim(100, metric=""), tiny_ds).status == "unknown"


def test_missing_year_uses_latest_available_year(tiny_ds):
    v = chk(claim(100, year=None), tiny_ds)           # latest non-null year is 2020 (2021 is null)
    assert v.status == "consistent" and v.official_year == 2020
    assert "latest available year (2020)" in v.reason


def test_aggregate_entities_are_usable(tiny_ds):
    v = chk(claim(50, country="World", cid="1W"), tiny_ds)
    assert v.status == "consistent" and v.official_value == 50.0


# ---- end to end with the real snapshot and the keyword matcher (no model needed) -----
def test_end_to_end_japan_life_expectancy(real_ds, tfidf):
    c = extract_claims("In 2020, life expectancy in Japan was 84.6 years.")[0]
    v = check_claim(c, dataset=real_ds, matcher=tfidf)
    assert v.status == "consistent" and v.indicator_id == "SP.DYN.LE00.IN" and v.official_year == 2020
    c2 = extract_claims("In 2020, life expectancy in Japan was 60 years.")[0]
    assert check_claim(c2, dataset=real_ds, matcher=tfidf).status == "inconsistent"


def test_end_to_end_population_scale(real_ds, tfidf):
    c = extract_claims("In 2021, the population of China was 1.4 billion.")[0]
    v = check_claim(c, dataset=real_ds, matcher=tfidf)
    assert v.indicator_id == "SP.POP.TOTL" and v.status == "consistent"
    c = extract_claims("In 2021, the population of China was 14 billion.")[0]
    assert check_claim(c, dataset=real_ds, matcher=tfidf).status == "inconsistent"


def test_end_to_end_unanswerable(real_ds, tfidf):
    c = extract_claims("In 2020, the number of dentists in Japan was 105,000.")[0]
    assert check_claim(c, dataset=real_ds, matcher=tfidf).status == "unknown"
    c = extract_claims("In 2020, life expectancy in Taiwan was 80.9 years.")[0]
    assert check_claim(c, dataset=real_ds, matcher=tfidf).status == "unknown"
    c = extract_claims("In 1950, life expectancy in Japan was 60 years.")[0]
    assert check_claim(c, dataset=real_ds, matcher=tfidf).status == "unknown"
