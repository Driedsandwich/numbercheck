"""Dump the Python extractor's claims (stdlib only: no numpy / torch / model).
usage: python3 -I -B tools/dump_py_extract.py SRC_DIR OUT.jsonl [SENTENCES.txt]
  SRC_DIR = the Python numbercheck folder (read only).  Without SENTENCES.txt: every item of eval/testset.jsonl."""
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from numbercheck.extract import extract_claims  # noqa: E402

if len(sys.argv) > 3:
    items = [{"id": f"x{i + 1:02d}", "text": ln.rstrip("\n")}
             for i, ln in enumerate(open(sys.argv[3], encoding="utf-8")) if ln.strip()]
else:
    items = [json.loads(ln) for ln in open(sys.argv[1] + "/eval/testset.jsonl", encoding="utf-8")]
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for it in items:
        cl = extract_claims(it["text"])
        out.write(json.dumps({"id": it["id"], "text": it["text"], "claims": [c.to_dict() for c in cl]},
                             ensure_ascii=False) + "\n")
print("items", len(items))
