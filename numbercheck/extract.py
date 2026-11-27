"""Rule-based extraction of numeric claims from English text.

`extract_claims(text, llm=None)` returns a list of `Claim`.  The deterministic
extractor uses regexes, a country name/alias list (built from the snapshot plus
a manual alias table) and scale words ("1.4 billion", "72.5 years", "65%").

LLM hook: pass `llm=callable`.  The callable receives the text and must return
a list of dicts with keys `raw`, `country`, `year`, `metric`, `value`, `unit`,
`scale` (any may be None).  No API key or network is needed unless *you* supply
an `llm` that needs one.  If the callable raises or returns nothing usable,
the rule-based extractor is used instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

SCALES: Dict[str, float] = {
    "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
    "k": 1e3, "m": 1e6, "mn": 1e6, "bn": 1e9, "tn": 1e12,
}
SCALE_CANON = {"k": "thousand", "m": "million", "mn": "million", "bn": "billion", "tn": "trillion"}


@dataclass
class Claim:
    raw: str                        # the sentence / clause the claim came from
    value: float                    # number as written (1.4 for "1.4 billion")
    unit: Optional[str] = None      # percent | years | usd | per_1000 | births_per_woman | people | None
    scale: Optional[str] = None     # thousand | million | billion | trillion | None
    country: Optional[str] = None   # canonical name (snapshot spelling) or the mention if not in snapshot
    country_id: Optional[str] = None  # World Bank entity id; None if no country / not in snapshot
    year: Optional[int] = None
    metric: str = ""                # metric phrase (what is being measured)
    value_text: str = ""            # the matched number expression, e.g. "$2.1 trillion"
    extra: dict = field(default_factory=dict)

    @property
    def multiplier(self) -> float:
        return SCALES.get(self.scale or "", 1.0)

    @property
    def scaled_value(self) -> float:
        return self.value * self.multiplier

    def to_dict(self) -> dict:
        d = asdict(self)
        d["scaled_value"] = self.scaled_value
        return d


# ---------------------------------------------------------------------------
# country aliases
# ---------------------------------------------------------------------------
# snapshot name (as in the API) -> extra spellings
MANUAL_ALIASES: Dict[str, List[str]] = {
    "Egypt, Arab Rep.": ["Egypt"],
    "Korea, Rep.": ["South Korea", "Republic of Korea", "Korea (South)"],
    "Korea, Dem. People's Rep.": ["North Korea", "DPRK"],
    "Congo, Dem. Rep.": ["DR Congo", "DRC", "Democratic Republic of the Congo", "Democratic Republic of Congo",
                         "Congo-Kinshasa"],
    "Congo, Rep.": ["Republic of the Congo", "Republic of Congo", "Congo-Brazzaville"],
    "Bahamas, The": ["Bahamas", "The Bahamas"],
    "Gambia, The": ["Gambia", "The Gambia"],
    "Iran, Islamic Rep.": ["Iran"],
    "Russian Federation": ["Russia"],
    "Turkiye": ["Turkey", "Türkiye"],
    "Venezuela, RB": ["Venezuela"],
    "Viet Nam": ["Vietnam"],
    "Yemen, Rep.": ["Yemen"],
    "Syrian Arab Republic": ["Syria"],
    "Lao PDR": ["Laos"],
    "Kyrgyz Republic": ["Kyrgyzstan"],
    "Slovak Republic": ["Slovakia"],
    "Czechia": ["Czech Republic"],
    "Cabo Verde": ["Cape Verde"],
    "Cote d'Ivoire": ["Ivory Coast", "Côte d'Ivoire"],
    "Micronesia, Fed. Sts.": ["Micronesia", "Federated States of Micronesia"],
    "Somalia, Fed. Rep.": ["Somalia"],
    "Hong Kong SAR, China": ["Hong Kong"],
    "Macao SAR, China": ["Macau", "Macao"],
    "Brunei Darussalam": ["Brunei"],
    "St. Kitts and Nevis": ["Saint Kitts and Nevis"],
    "St. Lucia": ["Saint Lucia"],
    "St. Vincent and the Grenadines": ["Saint Vincent and the Grenadines"],
    "Naoero": ["Nauru"],
    "Eswatini": ["Swaziland"],
    "Myanmar": ["Burma"],
    "Timor-Leste": ["East Timor"],
    "United States": ["US", "USA", "U.S.", "U.S.A.", "United States of America"],
    "United Kingdom": ["UK", "U.K.", "Britain", "Great Britain"],
    "United Arab Emirates": ["UAE"],
    "West Bank and Gaza": ["Palestine", "Palestinian territories"],
    "Puerto Rico (US)": ["Puerto Rico"],
    "Virgin Islands (U.S.)": ["US Virgin Islands", "U.S. Virgin Islands"],
    "Sint Maarten (Dutch part)": ["Sint Maarten"],
    "St. Martin (French part)": ["Saint Martin", "St. Martin"],
    "Curacao": ["Curaçao"],
    "North Macedonia": ["Macedonia"],
    "Slovenia": [],
    "World": ["the world", "the global total", "worldwide"],
    "European Union": ["EU", "the EU"],
    "Euro area": ["the euro area", "eurozone", "the eurozone"],
    "OECD members": ["OECD countries", "the OECD"],
    "Not classified": [],
}
# Real places that are *not* in the World Bank snapshot (so claims about them are "unknown").
UNLISTED_PLACES = [
    "Taiwan", "Vatican City", "Western Sahara", "Cook Islands", "Niue", "Anguilla",
    "Montserrat", "Tokelau", "Falkland Islands", "Saint Helena", "Wallis and Futuna",
    "Greenland Sea", "Antarctica", "Svalbard", "Pitcairn Islands",
]
# Aliases that must match case-sensitively (short / ambiguous).
CASE_SENSITIVE = {"US", "UK", "UAE", "EU", "DRC", "USA", "DPRK", "U.S.", "U.K.", "U.S.A."}
# Bare names that are ambiguous and are deliberately not mapped.
AMBIGUOUS_BARE = {"congo", "korea", "guinea", "sudan", "samoa", "georgia_us"}


def _norm(s: str) -> str:
    s = s.lower().replace("&", " and ")
    s = s.replace("’", "'")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _name_variants(name: str) -> List[str]:
    """Spelling variants derived from a snapshot name."""
    out = [name]
    if name.startswith("St. "):
        out.append("Saint " + name[4:])
    # "Hong Kong SAR, China" style handled by manual aliases; strip parentheticals
    plain = re.sub(r"\s*\(.*?\)", "", name).strip()
    if plain != name:
        out.append(plain)
    return out


class CountryTable:
    """alias -> (country_id | None, canonical name)."""

    def __init__(self, entities: Dict[str, Tuple[str, str, bool]]):
        self.alias: Dict[str, Tuple[Optional[str], str]] = {}
        self.cs_alias: Dict[str, Tuple[Optional[str], str]] = {}
        self.is_aggregate: Dict[str, bool] = {}
        for cid, (name, _iso3, agg) in entities.items():
            self.is_aggregate[cid] = agg
            names = _name_variants(name) + MANUAL_ALIASES.get(name, [])
            for n in names:
                self._add(n, cid, name)
        for n in UNLISTED_PLACES:
            self._add(n, None, n)
        # longest first for greedy matching
        keys = sorted(set(self.alias) | set(self.cs_alias), key=lambda k: (-len(k), k))
        self._patterns = []
        for k in keys:
            if k in self.cs_alias:
                pat = re.compile(r"(?<![\w.])" + re.escape(k) + r"(?![\w])")
                self._patterns.append((pat, self.cs_alias[k], True))
            else:
                pat = re.compile(r"(?<![\w])" + re.escape(k) + r"(?![\w])", re.IGNORECASE)
                self._patterns.append((pat, self.alias[k], False))

    def _add(self, alias: str, cid: Optional[str], canonical: str) -> None:
        if alias in CASE_SENSITIVE:
            self.cs_alias[alias] = (cid, canonical)
        else:
            self.alias[_norm(alias)] = (cid, canonical)

    def find(self, text: str) -> List[Tuple[int, int, Optional[str], str]]:
        """Non-overlapping, longest-first country mentions: (start, end, id, canonical)."""
        taken: List[Tuple[int, int]] = []
        found = []
        t = text.replace("’", "'")
        for pat, (cid, canon), _cs in self._patterns:
            for m in pat.finditer(t):
                s, e = m.span()
                if any(s < te and ts < e for ts, te in taken):
                    continue
                taken.append((s, e))
                found.append((s, e, cid, canon))
        found.sort()
        return found

    def resolve(self, name: str) -> Optional[str]:
        """Resolve a free-text country name to a World Bank entity id (None if unknown)."""
        hits = self.find(name)
        return hits[0][2] if hits else None


_TABLE: Optional[CountryTable] = None


def country_table() -> CountryTable:
    global _TABLE
    if _TABLE is None:
        from .data import load_dataset
        _TABLE = CountryTable(load_dataset().entities)
    return _TABLE


# ---------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(
    r"(?P<cur>US\$|\$|USD\s?)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<scale>trillion|billion|million|thousand)\b|(?P<abbr>bn|tn|mn|k|m)\b)?"
    r"(?P<tail>\s?(?:%|percent\b|per cent\b|years?\b|yrs?\b|dollars\b|US dollars\b|people\b|persons\b|inhabitants\b|residents\b))?",
    re.IGNORECASE,
)
_PER_1000_RE = re.compile(r"\s*(?:deaths\s+)?per\s+1,?000(?:\s+live\s+births?)?", re.IGNORECASE)
_PER_WOMAN_RE = re.compile(r"\s*(?:births|children|babies)\s+per\s+woman", re.IGNORECASE)
_YEAR_PREP = re.compile(r"(?:\bin|\bduring|\bby|\bof|\bfor|\bsince|\bas of|\baround|\bcirca|\bfrom|\bthrough|\buntil|\bin the year|\bfiscal|\byear|\()\s*$",
                        re.IGNORECASE)
_EXCLUDE_BEFORE = re.compile(r"(?:\bper\s+|\bunder[\s-]|\bages?d?\s+|\baged\s+|\bover\s+age\s+|\b[Gg]roup\s+|\bTop\s+|\bQ|\bage\s+of\s+)$")

FILLER = set("""
a an the of in on at to for by with from and or as that which who it its their his her this these those
was were is are be been being am has have had having do does did
stood stands stand reached reaches reach remained remains remain hit hits totaled totalled totals total came
amounted amounts estimated estimate estimates recorded record recorded reported reports measured rose rise fell fall
about around approximately roughly nearly almost over than some only just
according data official officially statistics statistic world bank worldbank figures figure
reports report showed shows show indicate indicates indicated
there overall currently now latest recent most
s
""".split())
# 'total' is kept out of FILLER-removal where it is part of a metric phrase (see _clean_phrase)
_KEEP_FOR_METRIC = {"total"}


def _sentences(text: str) -> List[str]:
    t = re.sub(r"\bU\.S\.A?\.?", "US", text)
    t = re.sub(r"\bU\.K\.", "UK", t)
    t = re.sub(r"\s+", " ", t.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])|;\s+|\n+", t)
    return [p.strip() for p in parts if p.strip()]


@dataclass
class _Num:
    start: int
    end: int
    value: float
    scale: Optional[str]
    unit: Optional[str]
    text: str
    is_year: bool = False


def _find_numbers(s: str) -> List[_Num]:
    out: List[_Num] = []
    for m in _NUM_RE.finditer(s):
        a = m.start()
        # avoid digits that are part of a word/identifier, e.g. "COVID19", "x2"
        if a > 0 and (s[a - 1].isalpha() and not m.group("cur")):
            continue
        before = s[max(0, a - 12):a]
        if _EXCLUDE_BEFORE.search(before) and not m.group("cur"):
            # "per 1,000", "under-5", "ages 15": part of the metric definition, not the claim value
            continue
        num = m.group("num")
        val = float(num.replace(",", ""))
        end = m.end()
        scale = (m.group("scale") or m.group("abbr") or "").lower() or None
        if scale in SCALE_CANON:
            scale = SCALE_CANON[scale]
        unit: Optional[str] = None
        tail = (m.group("tail") or "").strip().lower()
        if m.group("cur") or tail in ("dollars", "us dollars"):
            unit = "usd"
        elif tail in ("%", "percent", "per cent"):
            unit = "percent"
        elif tail.startswith("year") or tail.startswith("yr"):
            unit = "years"
        elif tail in ("people", "persons", "inhabitants", "residents"):
            unit = "people"
        # per-1,000 / births-per-woman suffix
        rest = s[end:]
        m2 = _PER_1000_RE.match(rest)
        if m2 and unit is None:
            unit, end = "per_1000", end + m2.end()
        else:
            m3 = _PER_WOMAN_RE.match(rest)
            if m3 and unit is None:
                unit, end = "births_per_woman", end + m3.end()
        out.append(_Num(a, end, val, scale, unit, s[a:end].strip(), False))
    # year classification
    bare = [n for n in out if n.unit is None and n.scale is None and "," not in n.text
            and re.fullmatch(r"\d{4}", n.text) and 1800 <= n.value <= 2100]
    others = [n for n in out if n not in bare]
    for n in bare:
        prep = bool(_YEAR_PREP.search(s[:n.start]))
        if prep or others:
            n.is_year = True
    return out


def _clean_phrase(s: str) -> str:
    s = re.sub(r"according to [^,.]*", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"[“”\"()\[\],:;?!]", " ", s)
    s = re.sub(r"'s\b", " ", s)
    s = re.sub(r"(?<=\w)\.(?=\s|$)", " ", s)
    toks = [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", s)]
    kept = []
    for t in toks:
        tl = t.lower().strip("'-")
        if tl in FILLER and tl not in _KEEP_FOR_METRIC:
            continue
        kept.append(tl)
    # a lone "total" next to nothing else is not a metric
    return " ".join(kept).strip()


def _rule_extract(text: str) -> List[Claim]:
    table = country_table()
    claims: List[Claim] = []
    for sent in _sentences(text):
        nums = _find_numbers(sent)
        years = [n for n in nums if n.is_year]
        values = [n for n in nums if not n.is_year]
        if not values:
            continue
        # only numbers carrying a unit/scale are "strong"; if any exist, drop bare ones that look incidental
        strong = [n for n in values if n.unit or n.scale]
        if strong:
            values = strong
        elif len(values) > 1:
            values = values[:1]
        mentions = table.find(sent)
        year = int(years[0].value) if years else None
        prev_end = 0
        for i, v in enumerate(values):
            if len(values) == 1:
                seg_s, seg_e = 0, len(sent)
                seg_mentions = mentions
            else:
                nxt = values[i + 1].start if i + 1 < len(values) else len(sent)
                seg_s, seg_e = prev_end, max(v.end, min(nxt, len(sent)) if i + 1 == len(values) else v.end)
                seg_mentions = [m for m in mentions if m[0] >= seg_s and m[1] <= seg_e] or mentions
            prev_end = v.end
            seg = sent[seg_s:seg_e]
            # blank out country mentions, year numbers and the value expression in the segment
            blank = list(seg)
            def kill(a: int, b: int) -> None:
                a2, b2 = max(a - seg_s, 0), min(b - seg_s, len(seg))
                for k in range(a2, b2):
                    blank[k] = " "
            for ms, me, _cid, _c in mentions:
                kill(ms, me)
            for n in nums:
                kill(n.start, n.end)
            phrase = _clean_phrase("".join(blank))
            country_name, cid = None, None
            if seg_mentions:
                _s, _e, cid, country_name = seg_mentions[0]
            claims.append(Claim(raw=sent, value=v.value, unit=v.unit, scale=v.scale, country=country_name,
                                country_id=cid, year=year, metric=phrase, value_text=v.text))
    return claims


def claims_from_dicts(items: List[dict], text: str = "") -> List[Claim]:
    """Build Claims from LLM-style dicts (country names are resolved through the alias table)."""
    out = []
    for it in items:
        try:
            val = float(it["value"])
        except (KeyError, TypeError, ValueError):
            continue
        cname = it.get("country")
        cid, canon = None, cname
        if cname:
            hits = country_table().find(str(cname))
            if hits:
                _s, _e, cid, canon = hits[0]
        yr = it.get("year")
        out.append(Claim(raw=it.get("raw") or text, value=val, unit=it.get("unit"), scale=it.get("scale"),
                         country=canon, country_id=cid, year=int(yr) if yr not in (None, "") else None,
                         metric=it.get("metric") or "", value_text=str(it.get("value_text") or it["value"]),
                         extra={"source": "llm"}))
    return out


def extract_claims(text: str, llm: Optional[Callable[[str], List[dict]]] = None) -> List[Claim]:
    """Extract numeric claims from `text`.

    llm: optional callable `text -> list[dict]` (see module docstring).  When given and it returns
    usable items they are used; otherwise (or on any exception) the rule-based extractor runs.
    """
    if llm is not None:
        try:
            items = llm(text)
            claims = claims_from_dicts(items or [], text)
            if claims:
                return claims
        except Exception:  # noqa: BLE001 - any failure falls back to rules
            pass
    return _rule_extract(text)
