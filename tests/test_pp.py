"""Share (%) indicators are judged by the difference in percentage points, other indicators by relative difference."""
import pytest

from numbercheck.cli import main as cli_main
from numbercheck.extract import Claim
from numbercheck.verify import DEFAULT_PP_TOLERANCE, check_claim

from conftest import StubMatcher


def pct_claim(value, year=2020):
    return Claim(raw="x", value=value, unit="percent", scale=None, country="Japan", country_id="JP", year=year,
                 metric="test share")


def chk(c, ds, iid="T.PCT", name="Test share (% of population)", **kw):
    return check_claim(c, dataset=ds, matcher=StubMatcher(iid, name, 0.9), **kw)


def test_default_pp_tolerance_is_2():
    assert DEFAULT_PP_TOLERANCE == 2.0


# official value 40.0 (T.PCT, Japan, 2020)
@pytest.mark.parametrize("claimed,status", [
    (40.0, "consistent"),
    (42.0, "consistent"), (38.0, "consistent"),            # exactly on the 2 pp boundary
    (42.01, "inconsistent"), (37.99, "inconsistent"),      # just beyond it
    (43.0, "inconsistent"), (0.0, "inconsistent"),
])
def test_pp_boundary(tiny_ds, claimed, status):
    v = chk(pct_claim(claimed), tiny_ds)
    assert v.status == status
    assert v.threshold_kind == "pp" and v.threshold_value == 2.0
    assert v.difference_pp == pytest.approx(abs(claimed - 40.0))


def test_pp_catches_what_relative_hides(tmp_path):
    """95 vs 98 (the Norway internet example): 3.06% relative -> consistent under 5%, but 3 pp -> inconsistent."""
    from conftest import _write_snapshot
    from numbercheck.data import Dataset
    _write_snapshot(tmp_path, "T.NET", "Individuals using the Internet (% of population)", [("NO", "Norway", "NOR", 2019, 98.0)])
    ds = Dataset(tmp_path)
    c = Claim(raw="x", value=95.0, unit="percent", scale=None, country="Norway", country_id="NO", year=2019, metric="internet")
    v = chk(c, ds, iid="T.NET", name="Individuals using the Internet (% of population)")
    assert v.status == "inconsistent" and v.difference_pp == pytest.approx(3.0) and v.threshold_kind == "pp"
    assert v.relative_difference == pytest.approx(3 / 98)                         # still reported
    old = chk(c, ds, iid="T.NET", name="Individuals using the Internet (% of population)", pp_tolerance=None)
    assert old.status == "consistent" and old.threshold_kind == "relative" and old.difference_pp is None


def test_pp_tolerance_is_configurable(tiny_ds):
    assert chk(pct_claim(44.0), tiny_ds, pp_tolerance=5.0).status == "consistent"
    assert chk(pct_claim(46.0), tiny_ds, pp_tolerance=5.0).status == "inconsistent"
    assert chk(pct_claim(40.4), tiny_ds, pp_tolerance=0.3).status == "inconsistent"
    assert chk(pct_claim(40.3), tiny_ds, pp_tolerance=0.3).status == "consistent"   # float noise absorbed


def test_non_percent_indicators_stay_relative(tiny_ds):
    c = Claim(raw="x", value=104.0, unit="years", scale=None, country="Japan", country_id="JP", year=2020, metric="x")
    v = chk(c, tiny_ds, iid="T.YRS", name="Test years (years)")
    assert v.status == "consistent" and v.threshold_kind == "relative" and v.threshold_value == 0.05
    assert v.difference_pp is None and v.relative_difference == pytest.approx(0.04)
    # a 3-unit gap on a non-% indicator is judged relatively, not by the 2 pp line
    c3 = Claim(raw="x", value=103.0, unit="years", scale=None, country="Japan", country_id="JP", year=2020, metric="x")
    assert chk(c3, tiny_ds, iid="T.YRS", name="Test years (years)", pp_tolerance=0.5).status == "consistent"


def test_cli_exposes_pp_option(capsys):
    cli_main(["check", "In 2019, 95% of people in Norway were using the internet.", "--method", "tfidf",
              "--pp-tolerance", "5"])
    out = capsys.readouterr().out
    assert '"threshold_kind": "pp"' in out and '"status": "consistent"' in out
