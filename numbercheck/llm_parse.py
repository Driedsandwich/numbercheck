"""LLM reads the *shape* of a claim; the code does every lookup and every calculation.

`parse_claims(items)` sends claims (id, text, optional fact-check date - nothing else) to Claude Haiku in
batches and returns, per claim, a list of `Parsed` assertions (kind level / change / compare / other).
The model is told to read only: no statistics, no arithmetic, no true/false.  `numbercheck.verify.check_parsed`
then looks the values up in the series store and computes differences / ratios in code.

Calls are limited (`MAX_CALLS`, counted from the call log lines in the cache file) and every answer is cached in a
JSONL file, so a claim batch that was answered once is never sent again.  Tests use stored answers
(`parse_response`), never the CLI.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

PROMPT_VERSION = "v2"  # v1 -> v2 after the dev run: added the "N out of M" and "1:N" rules (dev re-sent, test never sent with v1)
BATCH_SIZE = 20
MAX_CALLS = 20
CLAUDE_BIN = os.environ.get("NUMBERCHECK_CLAUDE_BIN", "claude")
# an empty folder (created by the caller) - the CLI must not see any project files
DEFAULT_CWD = Path(os.environ.get("NUMBERCHECK_LLM_CWD", "/tmp/numbercheck_llm_cwd"))
CLI_FLAGS = ["--model", "haiku", "--setting-sources", "", "--tools", "", "--no-session-persistence"]

KINDS = ("level", "change", "compare", "other")
UNITS = ("percent", "years", "usd", "per_1000", "births_per_woman", "people", "other")
SCALES = ("thousand", "million", "billion", "trillion")
COMPARATORS = ("eq", "approx", "gt", "ge", "lt", "le")
DIRECTIONS = ("up", "down")
CHANGE_TYPES = ("absolute", "percent", "pp", "factor")
RELATIONS = ("gt", "lt", "ratio", "pct_more", "pct_less")

INSTRUCTIONS = """You turn short fact-check claims into a structured form. You only READ the claim.
You never calculate, never look up or recall any statistic, never judge whether a claim is true.
Do not guess years: copy only what the text says. The "date" of a claim is when the fact-check was written; it is context only, do not use it to fill years.

Input: a JSON list of {"id", "claim", "date"}.
Output: ONLY one JSON object, no markdown, no comments:
{"results":[{"id":"<id>","assertions":[A, ...]}, ...]}
One entry per input id, same order. "assertions" = the checkable statements in the claim that are about a quantity (a number, share, rate, amount) of a country or of the world, at most 3, the most central first. Use [] when the claim has no such statement (purely qualitative, about a person, a law, a forecast, etc.).

Each assertion A is an object with exactly these keys (use null for anything not stated):
"kind": "level" = one quantity at one time ("population is 40 million", "unemployment was 14% in 2020");
        "change" = an increase/decrease/growth between two times ("fell 42% since 1990", "up by 5 million over 8 years", "doubled");
        "compare" = one quantity set against another quantity of another country or another time, without a stated value for both ("higher than Japan", "more than in 2010", "twice as large as Ghana's");
        "other" = anything else (averages, rankings, shares of a total across countries, projections, several different quantities in one statement, no country or world).
"country": the country/region/world the quantity is about, as written in the claim ("World" for global); null if none is named.
"metric": a short noun phrase in the claim's own words for what is measured (e.g. "life expectancy", "CO2 emissions", "share of electricity from wind"); no number, country or year in it.
"value": the stated number as a plain number (remove thousands separators, turn number words into digits: "two"->2, "a quarter"->25 with unit "percent"). Do NOT apply the scale. null if no number. For "doubled" use 2 with change_type "factor"; "halved" 0.5 factor; "tripled" 3 factor.
"scale": "thousand" | "million" | "billion" | "trillion" if the number is written with it ("1.4 billion" -> value 1.4, scale "billion"), else null.
"unit": unit of the stated value: "percent" | "years" | "usd" | "per_1000" | "births_per_woman" | "people" | "other" | null. A claim of percentage change has unit "percent".
"comparator": how the stated value relates to the true value: "approx" for about/around/roughly/estimated, "eq" for a plain statement, "gt" over/more than/exceeds, "ge" at least, "lt" under/less than/below, "le" at most; null if no value.
"year": the year (integer) the quantity refers to (level) or the subject's year (compare); null if the text gives none.
"year_end": for a level claim over a span of years, the last year ("between 2011 and 2014": year 2011, year_end 2014); else null.
"years_ago": "last year" -> 1, "two years ago" -> 2, "this year"/"currently"/"now" -> 0; else null.
"direction": for change: "up" or "down" (as the text says); else null.
"change_type": for change: "absolute" (an amount in the quantity's own unit, "by 5 million"), "percent" (relative change, "by 42%"), "pp" (percentage points), "factor" (a multiple: doubled, three times); else null.
"start": for change, the start year if the text gives one ("since 1990" -> 1990); else null.
"end": for change, the end year if the text gives one; else null.
"span_years": for change, a length in years if the text gives one ("in the last 30 years" -> 30, start and end null; "over 8 years" -> 8); else null.
"relation": for compare: "gt" (subject larger), "lt" (subject smaller), "ratio" (a multiple: "twice as large" -> value 2, "half as much" -> value 0.5), "pct_more" ("20% more than" -> value 20), "pct_less"; else null.
"other_country": for compare, the other country (null if the comparison is with another time of the same country).
"other_year": for compare, the other year (null if not stated).

Rules: if a claim gives two values ("64 years in 2018 from 53 years in 2005"), return two "level" assertions and do not compute the difference. Never add a number that is not in the text, except the digit forms listed above.
Shares written as fractions or "N out of M" become percent: "eight out of 10" -> value 80, unit "percent" (a quarter -> 25, half -> 50). A ratio written "1:N" -> value N, unit "other".

Examples (invented):
claim "Chile's life expectancy was 80 years in 2019." -> {"kind":"level","country":"Chile","metric":"life expectancy","value":80,"scale":null,"unit":"years","comparator":"eq","year":2019,"year_end":null,"years_ago":null,"direction":null,"change_type":null,"start":null,"end":null,"span_years":null,"relation":null,"other_country":null,"other_year":null}
claim "Peru's emissions fell by 30% since 2000." -> {"kind":"change","country":"Peru","metric":"emissions","value":30,"scale":null,"unit":"percent","comparator":"eq","year":null,"year_end":null,"years_ago":null,"direction":"down","change_type":"percent","start":2000,"end":null,"span_years":null,"relation":null,"other_country":null,"other_year":null}
claim "Norway has more than twice the GDP per person of Spain." -> {"kind":"compare","country":"Norway","metric":"GDP per person","value":2,"scale":null,"unit":null,"comparator":"gt","year":null,"year_end":null,"years_ago":null,"direction":null,"change_type":null,"start":null,"end":null,"span_years":null,"relation":"ratio","other_country":"Spain","other_year":null}
"""


@dataclass
class Parsed:
    kind: str = "other"
    country: Optional[str] = None
    metric: str = ""
    value: Optional[float] = None
    scale: Optional[str] = None
    unit: Optional[str] = None
    comparator: Optional[str] = None
    year: Optional[int] = None
    year_end: Optional[int] = None
    years_ago: Optional[int] = None
    direction: Optional[str] = None
    change_type: Optional[str] = None
    start: Optional[int] = None
    end: Optional[int] = None
    span_years: Optional[int] = None
    relation: Optional[str] = None
    other_country: Optional[str] = None
    other_year: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _num(x) -> Optional[float]:
    if x is None or isinstance(x, bool):
        return None
    try:
        return float(str(x).replace(",", "")) if isinstance(x, str) else float(x)
    except (TypeError, ValueError):
        return None


def _int(x) -> Optional[int]:
    v = _num(x)
    return int(round(v)) if v is not None else None


def _enum(x, allowed) -> Optional[str]:
    s = str(x).strip().lower() if x not in (None, "") else None
    return s if s in allowed else None


def _str(x) -> Optional[str]:
    return str(x).strip() or None if x not in (None, "") else None


def normalize_assertion(d: dict) -> Parsed:
    """Coerce one assertion dict from the model into a `Parsed` (wrong types become None; unknown kind -> other)."""
    kind = _enum(d.get("kind"), KINDS) or "other"
    return Parsed(kind=kind, country=_str(d.get("country")), metric=_str(d.get("metric")) or "",
                  value=_num(d.get("value")), scale=_enum(d.get("scale"), SCALES), unit=_enum(d.get("unit"), UNITS),
                  comparator=_enum(d.get("comparator"), COMPARATORS), year=_int(d.get("year")),
                  year_end=_int(d.get("year_end")), years_ago=_int(d.get("years_ago")),
                  direction=_enum(d.get("direction"), DIRECTIONS), change_type=_enum(d.get("change_type"), CHANGE_TYPES),
                  start=_int(d.get("start")), end=_int(d.get("end")), span_years=_int(d.get("span_years")),
                  relation=_enum(d.get("relation"), RELATIONS), other_country=_str(d.get("other_country")),
                  other_year=_int(d.get("other_year")))


class BrokenReply(ValueError):
    pass


def parse_response(text: str, ids: List[str]) -> Dict[str, List[Parsed]]:
    """Parse the model's reply for a batch.  Raises BrokenReply when it is not JSON of the promised shape or when
    the ids do not match the batch exactly (a missing or invented id counts as broken)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        raise BrokenReply("no JSON object in the reply")
    try:
        obj = json.loads(t[a:b + 1])
    except json.JSONDecodeError as e:
        raise BrokenReply(f"invalid JSON: {e}") from e
    res = obj.get("results") if isinstance(obj, dict) else None
    if not isinstance(res, list):
        raise BrokenReply("no 'results' list")
    out: Dict[str, List[Parsed]] = {}
    for r in res:
        if not isinstance(r, dict) or "id" not in r:
            raise BrokenReply("a result without id")
        rid = str(r["id"])
        asr = r.get("assertions")
        if not isinstance(asr, list) or any(not isinstance(x, dict) for x in asr):
            raise BrokenReply(f"assertions of {rid} are not a list of objects")
        if rid in out:
            raise BrokenReply(f"duplicate id {rid}")
        out[rid] = [normalize_assertion(x) for x in asr[:3]]
    if set(out) != set(ids):
        raise BrokenReply(f"ids differ: missing {sorted(set(ids) - set(out))[:3]}, extra {sorted(set(out) - set(ids))[:3]}")
    return out


def build_prompt(items: List[dict]) -> str:
    """items: dicts with id, text and optional date.  Only these three fields are sent."""
    payload = [{"id": it["id"], "claim": it["text"], "date": it.get("date") or None} for it in items]
    return INSTRUCTIONS + "\nInput:\n" + json.dumps(payload, ensure_ascii=False, indent=0) + "\n"


def batch_key(items: List[dict]) -> str:
    return hashlib.sha256((PROMPT_VERSION + build_prompt(items)).encode("utf-8")).hexdigest()[:16]


def call_haiku(prompt: str, cwd: Path = DEFAULT_CWD, timeout: int = 420) -> subprocess.CompletedProcess:
    """One `claude -p` call (Haiku, no tools, no settings, no session file).  stdin is closed; env is passed on."""
    return subprocess.run([CLAUDE_BIN, "-p", prompt] + CLI_FLAGS, cwd=str(cwd), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout, env=os.environ.copy())


# ---- cache -------------------------------------------------------------------------------------------------------
def read_cache(path: Path) -> List[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _append(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def count_calls(path: Path) -> int:
    return sum(1 for r in read_cache(path) if r.get("type") == "call")


def cached_batches(path: Path) -> Dict[str, dict]:
    return {r["key"]: r for r in read_cache(path) if r.get("type") == "batch"}


def parse_batch(items: List[dict], cache_path: Path, call: bool = False, max_calls: int = MAX_CALLS,
                runner: Callable[[str], subprocess.CompletedProcess] = None, canary: str = "") -> Optional[Dict[str, List[Parsed]]]:
    """Return parsed assertions for one batch from the cache; call the CLI only when `call` is true and the batch is not
    cached.  A broken reply is sent once more (2 calls at most per batch).  None = no usable answer."""
    key = batch_key(items)
    ids = [it["id"] for it in items]
    rec = cached_batches(cache_path).get(key)
    if rec:
        return {k: [Parsed(**p) for p in v] for k, v in rec["parsed"].items()}
    if not call:
        return None
    runner = runner or call_haiku
    prompt = build_prompt(items)
    for attempt in (1, 2):
        if count_calls(cache_path) >= max_calls:
            _append(cache_path, {"type": "refused", "key": key, "why": f"call limit {max_calls} reached"})
            return None
        t0 = time.time()
        try:
            cp = runner(prompt)
            rc, out, err = cp.returncode, cp.stdout, (cp.stderr or "")[-300:]
        except Exception as e:  # noqa: BLE001 - timeout / missing binary: counts as a call
            rc, out, err = -1, "", f"{type(e).__name__}: {e}"[:300]
        _append(cache_path, {"type": "call", "key": key, "attempt": attempt, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "seconds": round(time.time() - t0, 1), "returncode": rc, "n_claims": len(items),
                             "stderr_tail": err, "reply_chars": len(out or "")})
        try:
            parsed = parse_response(out, ids)
        except BrokenReply as e:
            _append(cache_path, {"type": "broken", "key": key, "attempt": attempt, "why": str(e), "raw": (out or "")[:6000]})
            continue
        _append(cache_path, {"type": "batch", "key": key, "prompt_version": PROMPT_VERSION, "ids": ids, "attempts": attempt,
                             "canary": canary, "raw": out, "parsed": {k: [p.to_dict() for p in v] for k, v in parsed.items()}})
        return parsed
    return None


def make_batches(items: List[dict], size: int = BATCH_SIZE) -> List[List[dict]]:
    return [items[i:i + size] for i in range(0, len(items), size)]
