"""Verify a claim against the snapshot.

All unit / scale logic lives here (not in the matcher), so the keyword baseline
(B1) differs from the main system only in the matcher it plugs in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import List, Optional

from .data import Dataset, load_dataset
from .extract import Claim, extract_claims
from .match import get_matcher

DEFAULT_TOLERANCE = 0.05
# Indicators whose unit is a share (%) are judged by the difference in percentage points (pp), not by the
# relative difference: 95% vs 98% is 3 pp apart (a 3.1% relative difference would hide it).
DEFAULT_PP_TOLERANCE = 2.0
# Confidence thresholds on the matcher's top score (calibrated on the non-held-out split
# by eval/run_eval.py --calibrate; see README).
DEFAULT_THRESHOLDS = {"embed": 0.38, "tfidf": 0.12}
SOURCE_URL = "https://data.worldbank.org/indicator/{id}"   # World Bank default; other stores give their own via .source_url()

# claim unit -> indicator unit kinds it can be compared with
UNIT_COMPAT = {
    "percent": {"percent"},
    "years": {"years"},
    "usd": {"usd"},
    "per_1000": {"per_1000"},
    "births_per_woman": {"births_per_woman"},
    "people": {"count"},
}


@dataclass
class Verdict:
    status: str                      # consistent | inconsistent | unknown
    claim: dict
    official_value: Optional[float] = None
    official_year: Optional[int] = None
    indicator_id: Optional[str] = None
    indicator_name: Optional[str] = None
    definition: Optional[str] = None
    relative_difference: Optional[float] = None
    reason: str = ""
    source_url: Optional[str] = None
    match_score: Optional[float] = None
    country: Optional[str] = None
    # which yardstick decided the verdict: "pp" (indicator is a share in %) or "relative" (everything else);
    # difference_pp is only set for "pp" (|claimed - official| in percentage points)
    threshold_kind: Optional[str] = None
    threshold_value: Optional[float] = None
    difference_pp: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


def unit_compatible(claim: Claim, unit_kind: str) -> bool:
    if claim.unit in UNIT_COMPAT:
        return unit_kind in UNIT_COMPAT[claim.unit]
    if claim.scale in ("thousand", "million", "billion", "trillion"):
        return unit_kind in ("count", "usd")   # "2 billion" with no unit: people or dollars
    return True


def relative_difference(claimed: float, official: float) -> Optional[float]:
    if official == 0:
        return 0.0 if claimed == 0 else None
    return abs(claimed - official) / abs(official)


def is_within(rel: float, tolerance: float) -> bool:
    # round away float noise so that exactly-on-the-boundary counts as consistent
    return round(rel, 12) <= round(tolerance, 12)


def _url(ds, iid: str) -> str:
    f = getattr(ds, "source_url", None)
    return f(iid) if f else SOURCE_URL.format(id=iid)


def check_claim(claim: Claim, tolerance: float = DEFAULT_TOLERANCE, threshold: Optional[float] = None,
                method: str = "embed", dataset: Optional[Dataset] = None, matcher=None,
                pp_tolerance: Optional[float] = DEFAULT_PP_TOLERANCE, as_of_year: Optional[int] = None) -> Verdict:
    """`tolerance` = relative tolerance (non-% indicators); `pp_tolerance` = tolerance in percentage points for
    indicators whose unit_kind is "percent" (None = use the relative rule for them too, i.e. the old behaviour).
    `as_of_year`: for claims without a year, use the latest value in or before that year (default: latest overall)."""
    ds = dataset or load_dataset()
    cdict = claim.to_dict()

    def unk(reason: str, **kw) -> Verdict:
        return Verdict("unknown", cdict, reason=reason, country=claim.country, **kw)

    if not claim.country:
        return unk("no country found in the claim")
    if claim.country_id is None or claim.country_id not in ds.entities:
        return unk(f"country '{claim.country}' is not in the statistics snapshot")
    if not claim.metric.strip():
        return unk("no metric phrase found in the claim")

    m = matcher or get_matcher(method, ds)
    thr = DEFAULT_THRESHOLDS.get(m.method, 0.3) if threshold is None else threshold
    cands = m.find(claim.metric, k=5)
    if not cands or cands[0].score < thr:
        best = f" (best: {cands[0].indicator_id} at {cands[0].score:.2f})" if cands else ""
        return unk(f"metric '{claim.metric}' could not be matched to an indicator with enough "
                   f"confidence (threshold {thr:.2f}){best}", match_score=cands[0].score if cands else None)
    chosen = None
    for c in cands:
        if c.score < thr:
            break
        if unit_compatible(claim, ds.indicators[c.indicator_id].unit_kind):
            chosen = c
            break
    if chosen is None:
        c0 = cands[0]
        return unk(f"best indicator {c0.indicator_id} ('{c0.indicator_name}') does not fit the claim's unit "
                   f"'{claim.unit or claim.scale}'", indicator_id=c0.indicator_id, indicator_name=c0.indicator_name,
                   definition=c0.definition, source_url=_url(ds, c0.indicator_id), match_score=c0.score)

    iid = chosen.indicator_id
    base = dict(indicator_id=iid, indicator_name=chosen.indicator_name, definition=chosen.definition,
                source_url=_url(ds, iid), match_score=chosen.score)
    note = ""
    if claim.year is None:
        latest = ds.latest(iid, claim.country_id, as_of_year) if as_of_year is not None else ds.latest(iid, claim.country_id)
        if latest is None:
            return unk("no data for this country and indicator in the snapshot", **base)
        year, off = latest
        note = (f"No year in the claim; used the latest available year ({year}). " if as_of_year is None else
                f"No year in the claim; used the latest available year up to {as_of_year} ({year}). ")
    else:
        year = claim.year
        off = ds.get(iid, claim.country_id, year)
        if off is None:
            return unk(f"no value for {claim.country} in {year} for {iid} in the snapshot "
                       f"(snapshot years: {ds.year_range()[0]}-{ds.year_range()[1]})", **base)
    rel = relative_difference(claim.scaled_value, off)
    use_pp = pp_tolerance is not None and ds.indicators[iid].unit_kind == "percent"
    if use_pp:
        diff_pp = abs(claim.scaled_value - off)
        ok = is_within(diff_pp, pp_tolerance)
        kind, tval = "pp", float(pp_tolerance)
        reason = (f"{note}Claimed {claim.scaled_value:g}% vs official {off:g}% ({year}): difference "
                  f"{diff_pp:.2f} pp {'<=' if ok else '>'} tolerance {pp_tolerance:g} pp.")
    else:
        diff_pp = None
        ok = rel is not None and is_within(rel, tolerance)
        kind, tval = "relative", float(tolerance)
        rel_s = "n/a (official value is 0)" if rel is None else f"{rel * 100:.1f}%"
        reason = (f"{note}Claimed {claim.scaled_value:g} vs official {off:g} ({year}): relative difference "
                  f"{rel_s} {'<=' if ok else '>'} tolerance {tolerance * 100:g}%.")
    return Verdict("consistent" if ok else "inconsistent", cdict, official_value=off, official_year=year,
                   relative_difference=rel, reason=reason, country=claim.country, threshold_kind=kind,
                   threshold_value=tval, difference_pp=diff_pp, **base)


def check_text(text: str, tolerance: float = DEFAULT_TOLERANCE, threshold: Optional[float] = None,
               method: str = "embed", llm=None, pp_tolerance: Optional[float] = DEFAULT_PP_TOLERANCE,
               dataset: Optional[Dataset] = None) -> List[Verdict]:
    return [check_claim(c, tolerance, threshold, method, dataset=dataset, pp_tolerance=pp_tolerance)
            for c in extract_claims(text, llm=llm)]


# =====================================================================================================================
# Checking a *parsed* claim (numbercheck.llm_parse.Parsed): the LLM only read the shape of the claim; every lookup and
# every difference / ratio / percentage below is computed here, in code.
#
# Rules (written after reading the dev answers of the model and before reading any answer for the test claims):
#   level    stated value vs the series value (same as check_claim for eq/approx; strict > >= < <= for gt/ge/lt/le,
#            no tolerance on those).  A level claim over a span of years -> unknown.
#   change   two series values (start, end) -> absolute difference / percent change / percentage points / factor,
#            compared with the stated size (magnitude) and the stated direction.  end missing -> latest year (up to
#            `as_of_year`); start missing but span_years given -> end - span_years; otherwise unknown.
#   compare  two series values (two countries in one year, or one country in two years) -> gt / lt, or a ratio, or a
#            percent difference, compared with the stated one.
#   other    -> unknown.
#   Tolerance: a stated *percentage* (percent change, percentage points, percent difference, or any quantity of a
#   series whose unit is %) -> `pp_tolerance` percentage points; everything else (amounts, factors, ratios) ->
#   `tolerance` relative.  No country, a country that is not in the store, no value/size, or a value missing in the
#   series -> unknown.
# =====================================================================================================================
from types import SimpleNamespace  # noqa: E402


def _pc_country(ds, name):
    from .extract import country_table
    if not name:
        return None, None
    hits = country_table().find(str(name))
    if not hits:
        return None, None
    _s, _e, cid, canon = hits[0]
    return (cid, canon) if cid in ds.entities else (None, canon)


def _pc_unit_ok(p, ds, kind_needed):
    """Return a function unit_kind -> bool for series selection (None = any unit)."""
    if kind_needed is None:
        return lambda uk: True
    pseudo = SimpleNamespace(unit=kind_needed[0], scale=kind_needed[1])
    return lambda uk: unit_compatible(pseudo, uk)


def _judge(claimed: float, actual: float, comparator, mode: str, tolerance: float, pp_tolerance: float):
    """(ok, text).  `comparator` says how the stated value relates to the true one: gt = true value is greater, etc.
    mode 'pp': eq/approx uses |difference| <= pp_tolerance; mode 'rel': relative difference <= tolerance."""
    c = comparator
    if c == "gt":
        return actual > claimed, f"actual {actual:g} {'>' if actual > claimed else 'is not >'} stated {claimed:g}"
    if c == "ge":
        ok = actual >= claimed or round(abs(actual - claimed), 12) == 0
        return ok, f"actual {actual:g} {'>=' if ok else 'is not >='} stated {claimed:g}"
    if c == "lt":
        return actual < claimed, f"actual {actual:g} {'<' if actual < claimed else 'is not <'} stated {claimed:g}"
    if c == "le":
        ok = actual <= claimed or round(abs(actual - claimed), 12) == 0
        return ok, f"actual {actual:g} {'<=' if ok else 'is not <='} stated {claimed:g}"
    if mode == "pp":
        d = abs(claimed - actual)
        ok = is_within(d, pp_tolerance)
        return ok, f"stated {claimed:g} vs actual {actual:g}: difference {d:.2f} {'<=' if ok else '>'} tolerance {pp_tolerance:g} pp"
    rel = relative_difference(claimed, actual)
    ok = rel is not None and is_within(rel, tolerance)
    rs = "n/a (actual is 0)" if rel is None else f"{rel * 100:.1f}%"
    return ok, f"stated {claimed:g} vs actual {actual:g}: relative difference {rs} {'<=' if ok else '>'} tolerance {tolerance * 100:g}%"


def check_parsed(p, tolerance: float = DEFAULT_TOLERANCE, threshold: Optional[float] = None, method: str = "embed",
                 dataset: Optional[Dataset] = None, matcher=None, pp_tolerance: float = DEFAULT_PP_TOLERANCE,
                 as_of_year: Optional[int] = None, claim_year: Optional[int] = None) -> Verdict:
    """Verify one `Parsed` assertion.  `as_of_year`: claims with no time use the latest value up to that year (default:
    latest overall).  `claim_year`: year of the fact-check date, used only to turn "last year" (years_ago >= 1) into a year."""
    ds = dataset or load_dataset()
    cdict = p.to_dict()
    cdict["scaled_value"] = None if p.value is None else p.value * SCALES_MULT.get(p.scale or "", 1.0)

    def unk(reason: str, **kw) -> Verdict:
        return Verdict("unknown", cdict, reason=reason, country=p.country, **kw)

    if p.kind not in ("level", "change", "compare"):
        return unk(f"kind '{p.kind}' is not checked (only level, change, compare)")
    cid, canon = _pc_country(ds, p.country)
    if not p.country:
        return unk("no country found in the claim")
    if cid is None:
        return unk(f"country '{p.country}' is not in the statistics snapshot")
    if not (p.metric or "").strip():
        return unk("no metric phrase found in the claim")
    scale_mult = SCALES_MULT.get(p.scale or "", 1.0)
    unit = None if p.unit in (None, "other") else p.unit
    comp = p.comparator
    if p.kind == "level":
        if p.value is None:
            return unk("no stated value in the claim")
        if p.year_end is not None and p.year_end != p.year:
            return unk("the claim refers to a span of years; spans are not checked")
        year = p.year
        if year is None and p.years_ago:
            if claim_year is None:
                return unk("relative year ('years ago') without a claim date")
            year = claim_year - p.years_ago
        if comp in (None, "eq", "approx"):
            c = Claim(raw=p.metric, value=p.value, unit=unit, scale=p.scale, country=canon, country_id=cid, year=year,
                      metric=p.metric, value_text=str(p.value), extra={"source": "parsed"})
            v = check_claim(c, tolerance, threshold, method, dataset=ds, matcher=matcher, pp_tolerance=pp_tolerance,
                            as_of_year=as_of_year)
            v.claim = cdict
            return v

    m = matcher or get_matcher(method, ds)
    thr = DEFAULT_THRESHOLDS.get(m.method, 0.3) if threshold is None else threshold

    # which series units may be compared with the quantity that is stated
    need = None
    if p.kind == "level":
        need = (unit, p.scale)
    elif p.kind == "change":
        ct = p.change_type
        if ct is None:
            return unk("change claim without a stated kind of change (absolute, percent, pp, factor)")
        if p.value is None:
            return unk("no stated size of the change")
        if ct == "absolute":
            need = (unit, p.scale)
        elif ct == "pp":
            need = ("percent", None)
    ok_unit = _pc_unit_ok(p, ds, need)
    cands = m.find(p.metric, k=5)
    if not cands or cands[0].score < thr:
        best = f" (best: {cands[0].indicator_id} at {cands[0].score:.2f})" if cands else ""
        return unk(f"metric '{p.metric}' could not be matched to an indicator with enough confidence (threshold {thr:.2f}){best}",
                   match_score=cands[0].score if cands else None)
    chosen = None
    for c in cands:
        if c.score < thr:
            break
        if ok_unit(ds.indicators[c.indicator_id].unit_kind):
            chosen = c
            break
    if chosen is None:
        c0 = cands[0]
        return unk(f"best indicator {c0.indicator_id} ('{c0.indicator_name}') does not fit the claim's unit "
                   f"'{unit or p.scale or p.change_type}'", indicator_id=c0.indicator_id, indicator_name=c0.indicator_name,
                   definition=c0.definition, source_url=_url(ds, c0.indicator_id), match_score=c0.score)
    iid = chosen.indicator_id
    ukind = ds.indicators[iid].unit_kind
    base = dict(indicator_id=iid, indicator_name=chosen.indicator_name, definition=chosen.definition,
                source_url=_url(ds, iid), match_score=chosen.score)

    def val_at(country_id, year):
        return ds.get(iid, country_id, year)

    def latest_year(country_id):
        lt = ds.latest(iid, country_id, as_of_year) if as_of_year is not None else ds.latest(iid, country_id)
        return lt[0] if lt else None

    def done(ok: bool, text: str, actual, year, mode, tval, rel=None, diff=None):
        return Verdict("consistent" if ok else "inconsistent", cdict, official_value=actual, official_year=year,
                       relative_difference=rel, reason=text, country=canon, threshold_kind=mode, threshold_value=tval,
                       difference_pp=diff, **base)

    # ---------------- level with > >= < <= -----------------
    if p.kind == "level":
        year = p.year
        if year is None and p.years_ago:
            year = claim_year - p.years_ago
        if year is None:
            y = latest_year(cid)
            if y is None:
                return unk("no data for this country and indicator in the snapshot", **base)
            year, note = y, f"No year in the claim; used the latest available year ({y}). "
        else:
            note = ""
        off = val_at(cid, year)
        if off is None:
            return unk(f"no value for {canon} in {year} for {iid} in the snapshot", **base)
        ok, txt = _judge(p.value * scale_mult, off, comp, "pp" if ukind == "percent" else "rel", tolerance, pp_tolerance)
        return done(ok, note + txt + f" ({year})", off, year, "strict", 0.0)

    # ---------------- change -----------------
    if p.kind == "change":
        end = p.end if p.end is not None else latest_year(cid)
        start = p.start
        if start is None and p.span_years:
            start = None if end is None else end - p.span_years
        if end is None or start is None:
            return unk("change claim without a usable start and end year", **base)
        if start >= end:
            return unk(f"start year {start} is not before end year {end}", **base)
        v0, v1 = val_at(cid, start), val_at(cid, end)
        if v0 is None or v1 is None:
            return unk(f"no value for {canon} in {start if v0 is None else end} for {iid} in the snapshot", **base)
        delta = v1 - v0
        if p.direction == "up" and delta < 0 or p.direction == "down" and delta > 0:
            return done(False, f"Claimed {p.direction}, but {iid} went from {v0:g} ({start}) to {v1:g} ({end}).", v1, end, "direction", 0.0)
        ct = p.change_type
        if ct == "absolute":
            claimed, actual = p.value * scale_mult, abs(delta)
            mode = "pp" if ukind == "percent" else "rel"
        elif ct == "pp":
            claimed, actual, mode = p.value, abs(delta), "pp"
        elif ct == "percent":
            if v0 == 0:
                return unk("change in percent undefined: the start value is 0", **base)
            claimed, actual, mode = p.value, abs(delta / v0 * 100.0), "pp"
        else:  # factor
            if v0 == 0:
                return unk("factor undefined: the start value is 0", **base)
            claimed, actual, mode = p.value, v1 / v0, "rel"
        ok, txt = _judge(claimed, actual, comp, mode, tolerance, pp_tolerance)
        return done(ok, f"{ct} change {start}->{end} ({v0:g} -> {v1:g}): " + txt, actual, end, mode,
                    pp_tolerance if mode == "pp" else tolerance)

    # ---------------- compare -----------------
    if p.relation is None:
        return unk("compare claim without a stated relation", **base)
    cid2, canon2 = (cid, canon)
    if p.other_country:
        cid2, canon2 = _pc_country(ds, p.other_country)
        if cid2 is None:
            return unk(f"country '{p.other_country}' is not in the statistics snapshot", **base)
    y1, y2 = p.year, p.other_year
    if cid2 != cid:                                  # two countries: the same year for both
        if y1 is None and y2 is None:
            ys = [y for y, v in ds.years(iid, cid).items() if v is not None and ds.get(iid, cid2, y) is not None
                  and (as_of_year is None or y <= as_of_year)]
            if not ys:
                return unk("no year with a value for both countries", **base)
            y1 = y2 = max(ys)
        else:
            y1 = y2 = y1 if y1 is not None else y2
    else:                                            # one country, two times: a missing time means 'latest'
        if y1 is None and y2 is None:
            return unk("compare claim with one country and no two times", **base)
        y1 = y1 if y1 is not None else latest_year(cid)
        y2 = y2 if y2 is not None else latest_year(cid)
        if y1 is None or y2 is None or y1 == y2:
            return unk("the two times to compare are missing or identical", **base)
    a, b = val_at(cid, y1), val_at(cid2, y2)
    if a is None or b is None:
        return unk(f"no value for {canon if a is None else canon2} in {y1 if a is None else y2} for {iid} in the snapshot", **base)
    where = f"{canon} {y1}: {a:g} vs {canon2} {y2}: {b:g}"
    rel_ = p.relation
    if rel_ in ("gt", "lt"):
        ok = a > b if rel_ == "gt" else a < b
        return done(ok, f"{where}; claimed {'greater' if rel_ == 'gt' else 'smaller'}: {'yes' if ok else 'no'}.", a, y1, "order", 0.0)
    if p.value is None:
        return unk("compare claim with a ratio or percent difference but no stated number", **base)
    if b == 0:
        return unk("comparison undefined: the reference value is 0", **base)
    if rel_ == "ratio":
        claimed, actual, mode = p.value, a / b, "rel"
    elif rel_ == "pct_more":
        claimed, actual, mode = p.value, (a / b - 1.0) * 100.0, "pp"
    else:  # pct_less
        claimed, actual, mode = p.value, (1.0 - a / b) * 100.0, "pp"
    ok, txt = _judge(claimed, actual, comp, mode, tolerance, pp_tolerance)
    return done(ok, f"{where}; {rel_}: " + txt, actual, y1, mode, pp_tolerance if mode == "pp" else tolerance)


SCALES_MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
