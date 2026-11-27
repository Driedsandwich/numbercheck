// numbercheck engine: a port of the Python numbercheck (extract.py, match.py, verify.py) to plain ES modules.
// Runs unchanged in the browser and in node.  No network, no key, no LLM: the only outside thing is the
// embedding function you inject (see embed_transformers.js), and that one only fetches the model once.
//
// Public API
//   const engine = await createEngine({ data, embed })
//     data   the parsed wb_compact.json
//     embed  async (texts: string[]) => number[][]   unit-length vectors (mean pooled, normalised)
//   engine.extractClaims(text)        -> Claim[]      (Python fields plus the UTF-16 span in text)
//   engine.find(phrase, k=5)          -> Candidate[]  (embedding match)
//   engine.checkClaim(claim)          -> Promise<Verdict>
//   engine.checkText(text)            -> Promise<Verdict[]>
// A Verdict has the same field names as the Python Verdict.to_dict():
//   status, claim, official_value, official_year, indicator_id, indicator_name, definition,
//   relative_difference, reason, source_url, match_score, country, threshold_kind, threshold_value, difference_pp.
//   Unknown verdicts also include a reason_code for UI translations.

export const DEFAULT_TOLERANCE = 0.05;
export const DEFAULT_PP_TOLERANCE = 2.0;
export const DEFAULT_THRESHOLD = 0.38;          // same value as Python DEFAULT_THRESHOLDS["embed"]
export const Q8_THRESHOLD = 0.37;              // calibrated for the app’s WASM backend

const SCALES = { thousand: 1e3, million: 1e6, billion: 1e9, trillion: 1e12, k: 1e3, m: 1e6, mn: 1e6, bn: 1e9, tn: 1e12 };
const SCALE_CANON = { k: "thousand", m: "million", mn: "million", bn: "billion", tn: "trillion" };
const UNIT_COMPAT = {
  percent: ["percent"], years: ["years"], usd: ["usd"], per_1000: ["per_1000"],
  births_per_woman: ["births_per_woman"], people: ["count"],
};

// ---------------------------------------------------------------------------
// number formatting that follows Python's  f"{x:g}"  /  f"{x:.2f}"  (6 significant digits for :g)
// ---------------------------------------------------------------------------
export function fmtG(x, prec = 6) {
  if (x === 0) return "0";
  if (!Number.isFinite(x)) return String(x);
  const e = x.toExponential(prec - 1);                // d.ddddde+X
  const exp = parseInt(e.split("e")[1], 10);
  const strip = (s) => (s.includes(".") ? s.replace(/0+$/, "").replace(/\.$/, "") : s);
  if (exp < -4 || exp >= prec) {
    const [m, ex] = e.split("e");
    const sign = ex[0] === "-" ? "-" : "+";
    const digits = ex.replace(/^[+-]/, "").padStart(2, "0");
    return strip(m) + "e" + sign + digits;
  }
  return strip(x.toFixed(Math.max(0, prec - 1 - exp)));
}

// ---------------------------------------------------------------------------
// dataset
// ---------------------------------------------------------------------------
export function loadDataset(data) {
  const entities = data.entities;                      // key -> {id, iso3, name, agg}
  const idToKey = new Map();
  for (const [k, e] of Object.entries(entities)) idToKey.set(e.id, k);
  const indicators = data.indicators;
  const series = data.series;                          // ind -> key -> [y0, v...]
  const get = (iid, cid, year) => {
    const key = idToKey.get(cid);
    const s = series[iid] && series[iid][key];
    if (!s) return null;
    const i = year - s[0] + 1;
    if (i < 1 || i >= s.length) return null;
    const v = s[i];
    return v === undefined ? null : v;
  };
  const latest = (iid, cid, maxYear = null) => {
    const key = idToKey.get(cid);
    const s = series[iid] && series[iid][key];
    if (!s) return null;
    for (let i = s.length - 1; i >= 1; i--) {
      const y = s[0] + i - 1;
      if (s[i] !== null && (maxYear === null || y <= maxYear)) return [y, s[i]];
    }
    return null;
  };
  return {
    entities, indicators, idToKey,
    hasEntity: (cid) => idToKey.has(cid),
    get, latest,
    yearRange: () => [data.year_min, data.year_max],
    sourceUrl: (iid) => indicators[iid].url,
    patterns: data.countryPatterns,
  };
}

// ---------------------------------------------------------------------------
// country table  (Python CountryTable.find)
// ---------------------------------------------------------------------------
const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");   // u-flag safe: only syntax characters

function buildCountryTable(ds) {
  const pats = ds.patterns.map(([k, key, canon, cs]) => {
    const cid = key === null ? null : ds.entities[key].id;
    const re = cs
      ? new RegExp("(?<![\\p{L}\\p{N}_.])" + escapeRe(k) + "(?![\\p{L}\\p{N}_])", "gu")
      : new RegExp("(?<![\\p{L}\\p{N}_])" + escapeRe(k) + "(?![\\p{L}\\p{N}_])", "giu");
    return { re, cid, canon };
  });
  return {
    find(text) {
      const taken = [];
      const found = [];
      const t = text.replace(/’/g, "'");
      for (const { re, cid, canon } of pats) {
        re.lastIndex = 0;
        for (const m of t.matchAll(re)) {
          const s = m.index, e = s + m[0].length;
          if (taken.some(([ts, te]) => s < te && ts < e)) continue;
          taken.push([s, e]);
          found.push([s, e, cid, canon]);
        }
      }
      found.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      return found;
    },
  };
}

// ---------------------------------------------------------------------------
// extraction (Python extract.py)
// ---------------------------------------------------------------------------
const NUM_RE_SRC =
  "(?<cur>US\\$|\\$|USD\\s?)?" +
  "(?<num>\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)" +
  "(?:\\s?(?<scale>trillion|billion|million|thousand)\\b|(?<abbr>bn|tn|mn|k|m)\\b)?" +
  "(?<tail>\\s?(?:%|percent\\b|per cent\\b|years?\\b|yrs?\\b|dollars\\b|US dollars\\b|people\\b|persons\\b|inhabitants\\b|residents\\b))?";
const PER_1000_RE = /^\s*(?:deaths\s+)?per\s+1,?000(?:\s+live\s+births?)?/i;
const PER_WOMAN_RE = /^\s*(?:births|children|babies)\s+per\s+woman/i;
const YEAR_PREP = /(?:\bin|\bduring|\bby|\bof|\bfor|\bsince|\bas of|\baround|\bcirca|\bfrom|\bthrough|\buntil|\bin the year|\bfiscal|\byear|\()\s*$/i;
const EXCLUDE_BEFORE = /(?:\bper\s+|\bunder[\s-]|\bages?d?\s+|\baged\s+|\bover\s+age\s+|\b[Gg]roup\s+|\bTop\s+|\bQ|\bage\s+of\s+)$/;

const FILLER = new Set(`
a an the of in on at to for by with from and or as that which who it its their his her this these those
was were is are be been being am has have had having do does did
stood stands stand reached reaches reach remained remains remain hit hits totaled totalled totals total came
amounted amounts estimated estimate estimates recorded record recorded reported reports measured rose rise fell fall
about around approximately roughly nearly almost over than some only just
according data official officially statistics statistic world bank worldbank figures figure
reports report showed shows show indicate indicates indicated
there overall currently now latest recent most
s
`.split(/\s+/).filter(Boolean));
const KEEP_FOR_METRIC = new Set(["total"]);

// Keep UTF-16 offsets into the original input while applying the extractor's
// normalization. The UI can then mark the exact occurrence of a repeated value.
function replaceWithOffsets(text, offsets, pattern, replacement) {
  let result = "";
  const mapped = [];
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    result += text.slice(cursor, match.index) + replacement;
    for (; cursor < match.index; cursor++) mapped.push(offsets[cursor]);
    for (let i = 0; i < replacement.length; i++) mapped.push(offsets[cursor + i]);
    cursor += match[0].length;
  }
  result += text.slice(cursor);
  for (; cursor <= text.length; cursor++) mapped.push(offsets[cursor]);
  return [result, mapped];
}

function sentences(text) {
  let offsets = Array.from({ length: text.length + 1 }, (_, index) => index);
  [text, offsets] = replaceWithOffsets(text, offsets, /\bU\.S\.A?\.?/g, "US");
  [text, offsets] = replaceWithOffsets(text, offsets, /\bU\.K\./g, "UK");
  [text, offsets] = replaceWithOffsets(text, offsets, /\s+/g, " ");
  const leading = text.length - text.trimStart().length;
  text = text.trim();
  const parts = [];
  let start = 0;
  for (const separator of text.matchAll(/(?<=[.!?])\s+(?=[A-Z"'(])|;\s+|\n+/g)) {
    parts.push([start, separator.index]);
    start = separator.index + separator[0].length;
  }
  parts.push([start, text.length]);
  return parts.flatMap(([from, to]) => {
    const raw = text.slice(from, to);
    const sentence = raw.trim();
    return sentence ? [{ sentence, offset: leading + from + raw.length - raw.trimStart().length, offsets }] : [];
  });
}

function findNumbers(s) {
  const out = [];
  const re = new RegExp(NUM_RE_SRC, "giu");
  for (const m of s.matchAll(re)) {
    const a = m.index;
    const g = m.groups;
    if (a > 0 && /\p{L}/u.test(s[a - 1]) && !g.cur) continue;
    const before = s.slice(Math.max(0, a - 12), a);
    if (EXCLUDE_BEFORE.test(before) && !g.cur) continue;
    const val = parseFloat(g.num.replace(/,/g, ""));
    let end = a + m[0].length;
    let scale = ((g.scale || g.abbr || "").toLowerCase()) || null;
    if (scale && SCALE_CANON[scale]) scale = SCALE_CANON[scale];
    let unit = null;
    const tail = (g.tail || "").trim().toLowerCase();
    if (g.cur || tail === "dollars" || tail === "us dollars") unit = "usd";
    else if (tail === "%" || tail === "percent" || tail === "per cent") unit = "percent";
    else if (tail.startsWith("year") || tail.startsWith("yr")) unit = "years";
    else if (["people", "persons", "inhabitants", "residents"].includes(tail)) unit = "people";
    const rest = s.slice(end);
    const m2 = PER_1000_RE.exec(rest);
    if (m2 && unit === null) { unit = "per_1000"; end += m2[0].length; }
    else {
      const m3 = PER_WOMAN_RE.exec(rest);
      if (m3 && unit === null) { unit = "births_per_woman"; end += m3[0].length; }
    }
    out.push({ start: a, end, value: val, scale, unit, text: s.slice(a, end).trim(), isYear: false });
  }
  const bare = out.filter((n) => n.unit === null && n.scale === null && !n.text.includes(",") &&
    /^\d{4}$/.test(n.text) && n.value >= 1800 && n.value <= 2100);
  const bareSet = new Set(bare);
  const others = out.filter((n) => !bareSet.has(n));
  for (const n of bare) {
    const prep = YEAR_PREP.test(s.slice(0, n.start));
    if (prep || others.length) n.isYear = true;
  }
  return out;
}

function cleanPhrase(s0) {
  let s = s0.replace(/according to [^,.]*/gi, " ");
  s = s.replace(/[“”"()\[\],:;?!]/g, " ");
  s = s.replace(/'s\b/g, " ");
  s = s.replace(/(?<=[\p{L}\p{N}_])\.(?=\s|$)/gu, " ");
  const toks = s.match(/[A-Za-z0-9][A-Za-z0-9\-']*/g) || [];
  const kept = [];
  for (const t of toks) {
    const tl = t.toLowerCase().replace(/^['-]+|['-]+$/g, "");
    if (FILLER.has(tl) && !KEEP_FOR_METRIC.has(tl)) continue;
    kept.push(tl);
  }
  return kept.join(" ").trim();
}

function makeClaim(o) {
  return Object.assign({ raw: "", value: 0, unit: null, scale: null, country: null, country_id: null, year: null,
    metric: "", value_text: "", extra: {} }, o);
}
export const multiplier = (c) => SCALES[c.scale || ""] ?? 1.0;
export const scaledValue = (c) => c.value * multiplier(c);
export function claimToDict(c) { return { ...c, scaled_value: scaledValue(c) }; }

function ruleExtract(text, table) {
  const claims = [];
  for (const { sentence: sent, offset, offsets } of sentences(text)) {
    const nums = findNumbers(sent);
    const years = nums.filter((n) => n.isYear);
    let values = nums.filter((n) => !n.isYear);
    if (!values.length) continue;
    const strong = values.filter((n) => n.unit || n.scale);
    if (strong.length) values = strong;
    else if (values.length > 1) values = values.slice(0, 1);
    const mentions = table.find(sent);
    const year = years.length ? Math.trunc(years[0].value) : null;
    let prevEnd = 0;
    values.forEach((v, i) => {
      let segS, segE, segMentions;
      if (values.length === 1) {
        segS = 0; segE = sent.length; segMentions = mentions;
      } else {
        const nxt = i + 1 < values.length ? values[i + 1].start : sent.length;
        segS = prevEnd;
        segE = Math.max(v.end, i + 1 === values.length ? Math.min(nxt, sent.length) : v.end);
        const inSeg = mentions.filter((m) => m[0] >= segS && m[1] <= segE);
        segMentions = inSeg.length ? inSeg : mentions;
      }
      prevEnd = v.end;
      const seg = sent.slice(segS, segE);
      const arr = seg.split("");
      const kill = (a, b) => {
        const a2 = Math.max(a - segS, 0), b2 = Math.min(b - segS, seg.length);
        for (let k = a2; k < b2; k++) arr[k] = " ";
      };
      for (const [ms, me] of mentions) kill(ms, me);
      for (const n of nums) kill(n.start, n.end);
      const phrase = cleanPhrase(arr.join(""));
      let countryName = null, cid = null;
      if (segMentions.length) { cid = segMentions[0][2]; countryName = segMentions[0][3]; }
      claims.push(makeClaim({ raw: sent, value: v.value, unit: v.unit, scale: v.scale, country: countryName,
        country_id: cid, year, metric: phrase, value_text: v.text,
        span: [offsets[offset + v.start], offsets[offset + v.start + v.text.length]] }));
    });
  }
  return claims;
}

// ---------------------------------------------------------------------------
// verification (Python verify.py: check_claim)
// ---------------------------------------------------------------------------
const round12 = (x) => Number(x.toFixed(12));
export const isWithin = (rel, tol) => round12(rel) <= round12(tol);
export function relativeDifference(claimed, official) {
  if (official === 0) return claimed === 0 ? 0.0 : null;
  return Math.abs(claimed - official) / Math.abs(official);
}
function unitCompatible(claim, unitKind) {
  if (claim.unit in UNIT_COMPAT) return UNIT_COMPAT[claim.unit].includes(unitKind);
  if (["thousand", "million", "billion", "trillion"].includes(claim.scale)) return unitKind === "count" || unitKind === "usd";
  return true;
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

export async function createEngine({ data, embed, threshold = DEFAULT_THRESHOLD, tolerance = DEFAULT_TOLERANCE,
                                     ppTolerance = DEFAULT_PP_TOLERANCE }) {
  const settings = { threshold, tolerance, ppTolerance };   // mutable: tests may change them
  const ds = loadDataset(data);
  const table = buildCountryTable(ds);
  const ids = Object.keys(ds.indicators).sort();
  const docs = ids.map((i) => `${ds.indicators[i].name}. ${ds.indicators[i].note}`);
  const names = ids.map((i) => ds.indicators[i].name);
  const docVecs = await embed(docs);
  const nameVecs = await embed(names);
  const qcache = new Map();

  async function find(phrase, k = 5) {
    phrase = (phrase || "").trim();
    if (!phrase) return [];
    let q = qcache.get(phrase);
    if (!q) { q = (await embed([phrase]))[0]; qcache.set(phrase, q); }
    const sc = ids.map((_, j) => Math.max(dot(docVecs[j], q), dot(nameVecs[j], q)));
    const order = sc.map((s, j) => j).sort((a, b) => sc[b] - sc[a] || a - b).slice(0, k);
    return order.map((j) => ({ indicator_id: ids[j], indicator_name: ds.indicators[ids[j]].name, score: sc[j],
      definition: docs[j], method: "embed" }));
  }

  async function checkClaim(claim) {
    const cdict = claimToDict(claim);
    const unk = (reason_code, reason, kw = {}) => ({ status: "unknown", claim: cdict, official_value: null, official_year: null,
      indicator_id: null, indicator_name: null, definition: null, relative_difference: null, reason, reason_code,
      source_url: null, match_score: null, country: claim.country, threshold_kind: null, threshold_value: null,
      difference_pp: null, ...kw });
    if (!claim.country) return unk("country_not_found", "no country found in the claim");
    if (claim.country_id === null || !ds.hasEntity(claim.country_id))
      return unk("country_unavailable", `country '${claim.country}' is not in the statistics snapshot`);
    if (!claim.metric.trim()) return unk("metric_not_found", "no metric phrase found in the claim");

    const cands = await find(claim.metric, 5);
    const thr = settings.threshold;
    const { tolerance, ppTolerance } = settings;
    if (!cands.length || cands[0].score < thr) {
      const best = cands.length ? ` (best: ${cands[0].indicator_id} at ${cands[0].score.toFixed(2)})` : "";
      return unk("indicator_unmatched", `metric '${claim.metric}' could not be matched to an indicator with enough confidence (threshold ${thr.toFixed(2)})${best}`,
        { match_score: cands.length ? cands[0].score : null });
    }
    let chosen = null;
    for (const c of cands) {
      if (c.score < thr) break;
      if (unitCompatible(claim, ds.indicators[c.indicator_id].unit_kind)) { chosen = c; break; }
    }
    if (chosen === null) {
      const c0 = cands[0];
      return unk("unit_mismatch", `best indicator ${c0.indicator_id} ('${c0.indicator_name}') does not fit the claim's unit '${claim.unit || claim.scale}'`,
        { indicator_id: c0.indicator_id, indicator_name: c0.indicator_name, definition: c0.definition,
          source_url: ds.sourceUrl(c0.indicator_id), match_score: c0.score });
    }
    const iid = chosen.indicator_id;
    const base = { indicator_id: iid, indicator_name: chosen.indicator_name, definition: chosen.definition,
      source_url: ds.sourceUrl(iid), match_score: chosen.score };
    let note = "", year, off;
    if (claim.year === null) {
      const lt = ds.latest(iid, claim.country_id);
      if (lt === null) return unk("series_unavailable", "no data for this country and indicator in the snapshot", base);
      [year, off] = lt;
      note = `No year in the claim; used the latest available year (${year}). `;
    } else {
      year = claim.year;
      off = ds.get(iid, claim.country_id, year);
      if (off === null) {
        const yr = ds.yearRange();
        return unk("year_unavailable", `no value for ${claim.country} in ${year} for ${iid} in the snapshot (snapshot years: ${yr[0]}-${yr[1]})`, base);
      }
    }
    const sv = scaledValue(claim);
    const rel = relativeDifference(sv, off);
    const usePp = ppTolerance !== null && ds.indicators[iid].unit_kind === "percent";
    let ok, kind, tval, reason, diffPp;
    if (usePp) {
      diffPp = Math.abs(sv - off);
      ok = isWithin(diffPp, ppTolerance);
      kind = "pp"; tval = ppTolerance;
      reason = `${note}Claimed ${fmtG(sv)}% vs official ${fmtG(off)}% (${year}): difference ${diffPp.toFixed(2)} pp ${ok ? "<=" : ">"} tolerance ${fmtG(ppTolerance)} pp.`;
    } else {
      diffPp = null;
      ok = rel !== null && isWithin(rel, tolerance);
      kind = "relative"; tval = tolerance;
      const relS = rel === null ? "n/a (official value is 0)" : `${(rel * 100).toFixed(1)}%`;
      reason = `${note}Claimed ${fmtG(sv)} vs official ${fmtG(off)} (${year}): relative difference ${relS} ${ok ? "<=" : ">"} tolerance ${fmtG(tolerance * 100)}%.`;
    }
    return { status: ok ? "consistent" : "inconsistent", claim: cdict, official_value: off, official_year: year,
      relative_difference: rel, reason, country: claim.country, threshold_kind: kind, threshold_value: tval,
      difference_pp: diffPp, ...base };
  }

  const extractClaims = (text) => ruleExtract(text, table);
  async function checkText(text) {
    const out = [];
    for (const c of extractClaims(text)) out.push(await checkClaim(c));
    return out;
  }
  return { settings, extractClaims, find, checkClaim, checkText, dataset: ds, indicatorIds: ids, countryTable: table };
}
