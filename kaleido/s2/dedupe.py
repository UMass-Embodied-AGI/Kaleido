"""First 20 of an S2 section: comments in like order, one per group; a comment whose text has cosine >= .7 to one already chosen is skipped,
and if fewer than 20 remain the skipped ones fill up in like order. Reads <out>/trace, writes <out>/sections.jsonl (the bench input) and
<out>/sections_likes.jsonl (plain like order).
python -m kaleido.s2.dedupe <out> [--th .7]   (GPU for the embeddings)"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, json
import numpy as np
from kaleido.common import embed
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--th", type=float, default=.7); ap.add_argument("--n", type=int, default=20); A = ap.parse_args(); O = Path(A.out)
def row(v, cs): return json.dumps({"pid": v, "system": "kaleido", "seed": SEED, "comments": [{"text": c["text"], "like": int(round(c["likes"])), "node": c["root"], "bin": c["bin"]} for c in cs]}, ensure_ascii=True) + "\n"   # ascii: as world.py
VIDS = (O / "vids.txt").read_text().strip().split(","); SEED = json.loads((O / "sections.jsonl").open().readline()).get("seed", 0); changed = []
with open(O / "sections.jsonl.tmp", "w") as fd, open(O / "sections_likes.jsonl.tmp", "w") as fl:
    for v in VIDS:
        env = [c for c in json.load(open(O / "trace" / f"{v}.json"))["env"] if not c.get("warm")]; E = np.asarray(embed([c["text"] for c in env]))
        s = sorted(env, key=lambda c: -c["likes"]); first, seen = [], set()   # same order as world.py readout top1root
        for c in s:
            if c["root"] not in seen: seen.add(c["root"]); first.append(c)
        ids = {c["k"] for c in first}; rest = [c for c in s if c["k"] not in ids]; pos = {c["k"]: i for i, c in enumerate(env)}
        ch, skip = [], []
        for c in first:
            if len(ch) == A.n: break
            (skip if any(float(E[pos[c["k"]]] @ E[pos[x["k"]]]) >= A.th for x in ch) else ch).append(c)
        ch = (ch + skip)[:A.n]; kept = {c["k"] for c in ch}; changed.append(len(kept - {c["k"] for c in first[:A.n]}))
        fd.write(row(v, ch + [c for c in first if c["k"] not in kept] + rest)); fl.write(row(v, first + rest))
(O / "sections.jsonl.tmp").replace(O / "sections.jsonl"); (O / "sections_likes.jsonl.tmp").replace(O / "sections_likes.jsonl")
print("dedupe", len(VIDS), "videos, first-20 comments changed per video", round(float(np.mean(changed)), 2), flush=True)
