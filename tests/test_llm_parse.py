"""llm_parse: shape of the model's reply, caching, call limit, retry - the model is never called (stored replies)."""
import json
import subprocess
from pathlib import Path

import pytest

from numbercheck import llm_parse as lp

FIX = json.loads((Path(__file__).parent / "fixtures" / "llm_reply_sample.json").read_text(encoding="utf-8"))
ITEMS = [dict(id=i, text=f"claim {i}", date="June 06, 2022") for i in FIX["ids"]]


class FakeCP:
    def __init__(self, out, rc=0):
        self.stdout, self.stderr, self.returncode = out, "", rc


def test_parse_stored_reply():
    got = lp.parse_response(FIX["reply"], FIX["ids"])
    assert list(got) == FIX["ids"] or set(got) == set(FIX["ids"])
    assert got["dev020"] == []
    p = got["dev021"][0]
    assert (p.kind, p.value, p.unit, p.comparator, p.year) == ("level", 40.0, "percent", "eq", None)
    q = got["dev023"][0]
    assert q.comparator == "gt" and q.years_ago == 0


def test_parse_accepts_code_fence_and_prose():
    txt = "Here you go:\n```json\n" + FIX["reply"] + "\n```"
    assert set(lp.parse_response(txt, FIX["ids"])) == set(FIX["ids"])


@pytest.mark.parametrize("bad", ["", "not json", '{"results": "x"}', '{"results":[{"id":"dev020"}]}',
                                 '{"results":[{"id":"dev020","assertions":["a"]}]}'])
def test_broken_replies(bad):
    with pytest.raises(lp.BrokenReply):
        lp.parse_response(bad, FIX["ids"])


def test_ids_must_match_exactly():
    reply = json.loads(FIX["reply"])
    reply["results"].pop()
    with pytest.raises(lp.BrokenReply):
        lp.parse_response(json.dumps(reply), FIX["ids"])
    reply = json.loads(FIX["reply"])
    reply["results"].append({"id": "zzz", "assertions": []})
    with pytest.raises(lp.BrokenReply):
        lp.parse_response(json.dumps(reply), FIX["ids"])


def test_normalize_coerces_types():
    p = lp.normalize_assertion({"kind": "weird", "value": "1,200", "unit": "furlongs", "year": "2019", "scale": "Million",
                                "comparator": "GT", "country": " Japan ", "metric": None, "start": 2000.0})
    assert p.kind == "other" and p.value == 1200.0 and p.unit is None and p.year == 2019
    assert p.scale == "million" and p.comparator == "gt" and p.country == "Japan" and p.metric == "" and p.start == 2000
    assert lp.normalize_assertion({"value": True}).value is None


def test_prompt_sends_only_id_claim_date():
    pr = lp.build_prompt([dict(id="a", text="X was 5.", date="May 1, 2020", label="Refuted", gold_series={"s"}, canary="c")])
    payload = json.loads(pr.split("Input:\n", 1)[1])
    assert payload == [{"id": "a", "claim": "X was 5.", "date": "May 1, 2020"}]
    assert "Refuted" not in pr.split("Input:\n", 1)[1]


def test_cached_batch_is_not_called_again(tmp_path, monkeypatch):
    cache = tmp_path / "c.jsonl"
    calls = []
    out = lp.parse_batch(ITEMS, cache, call=True, runner=lambda pr: (calls.append(pr), FakeCP(FIX["reply"]))[1])
    assert out is not None and len(calls) == 1 and lp.count_calls(cache) == 1
    # second time: from the cache; the CLI (subprocess.run) must not be touched even when call=True
    def boom(*a, **k):
        raise AssertionError("subprocess.run was called")
    monkeypatch.setattr(subprocess, "run", boom)
    again = lp.parse_batch(ITEMS, cache, call=True)
    assert again["dev021"][0].value == 40.0 and lp.count_calls(cache) == 1
    assert lp.parse_batch(ITEMS, tmp_path / "other.jsonl", call=False) is None     # no cache, no call


def test_broken_reply_is_sent_once_more_then_given_up(tmp_path):
    cache = tmp_path / "c.jsonl"
    seq = [FakeCP("garbage"), FakeCP(FIX["reply"])]
    out = lp.parse_batch(ITEMS, cache, call=True, runner=lambda pr: seq.pop(0))
    assert out is not None and lp.count_calls(cache) == 2
    cache2 = tmp_path / "d.jsonl"
    n = []
    out2 = lp.parse_batch(ITEMS, cache2, call=True, runner=lambda pr: (n.append(1), FakeCP("garbage"))[1])
    assert out2 is None and len(n) == 2 and lp.count_calls(cache2) == 2          # one retry, then None


def test_call_limit_is_enforced_from_the_log(tmp_path):
    cache = tmp_path / "c.jsonl"
    cache.write_text("".join(json.dumps({"type": "call", "key": "k", "attempt": 1}) + "\n" for _ in range(20)), encoding="utf-8")
    n = []
    out = lp.parse_batch(ITEMS, cache, call=True, runner=lambda pr: (n.append(1), FakeCP(FIX["reply"]))[1])
    assert out is None and not n


def test_cli_flags_and_cwd():
    assert lp.CLI_FLAGS == ["--model", "haiku", "--setting-sources", "", "--tools", "", "--no-session-persistence"]
    assert lp.make_batches(list(range(45))) == [list(range(20)), list(range(20, 40)), list(range(40, 45))]
