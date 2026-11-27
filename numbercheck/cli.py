"""Command line: `numbercheck check "<text>"` and `numbercheck find "<phrase>"`."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def check_text_json(text: str, tolerance: float = 0.05, threshold: Optional[float] = None,
                    method: str = "embed", pp_tolerance: Optional[float] = 2.0,
                    store: str = "wb") -> List[dict]:
    from .series import get_store
    from .verify import check_text
    return [v.to_dict() for v in check_text(text, tolerance=tolerance, threshold=threshold, method=method,
                                            pp_tolerance=pp_tolerance,
                                            dataset=None if store == "wb" else get_store(store))]


def find_json(phrase: str, k: int = 5, method: str = "embed") -> List[dict]:
    from .match import find_indicator
    return [c.to_dict() for c in find_indicator(phrase, k=k, method=method)]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="numbercheck", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check numeric claims in a text; prints JSON verdicts")
    c.add_argument("text")
    c.add_argument("--tolerance", type=float, default=0.05, help="relative tolerance (default 0.05)")
    c.add_argument("--pp-tolerance", type=float, default=2.0,
                   help="tolerance in percentage points for indicators measured in %% (default 2.0)")
    c.add_argument("--store", choices=["wb", "tsver"], default="wb",
                   help="series store: World Bank snapshot (default) or the TSVer / Our World in Data series")
    c.add_argument("--threshold", type=float, default=None, help="match-confidence threshold")
    c.add_argument("--method", choices=["embed", "tfidf"], default="embed")
    f = sub.add_parser("find", help="print indicator candidates for a metric phrase")
    f.add_argument("phrase")
    f.add_argument("-k", type=int, default=5)
    f.add_argument("--method", choices=["embed", "tfidf"], default="embed")
    a = p.parse_args(argv)
    if a.cmd == "check":
        out = check_text_json(a.text, a.tolerance, a.threshold, a.method, a.pp_tolerance, a.store)
        if not out:
            out = [{"status": "unknown", "reason": "no numeric claim found in the text"}]
    else:
        out = find_json(a.phrase, a.k, a.method)
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
