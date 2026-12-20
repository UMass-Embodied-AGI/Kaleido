"""S2 writer exemplars: for each group (k200 reading) of a video, the 10 exemplar videos (data/exemplars: top-80 liked top-level comments per
video, >= 20) posted before the target whose comments are nearest the reading (mean of the 20 best cosines), with those 20 comments each (the
numbers are the arguments; scripts/main/s2.sh passes 10 and 20). The writer page shows every listed video and comment. Comments come only
from the exemplar videos, never from the evaluated ones.
python -m kaleido.s2.exemplars <out dir> <S1 run>/k200 <vids file> [videos per group 10] [comments per video 20]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json, csv, collections
import numpy as np
from kaleido import config as CF
from kaleido.common import embed, bundle
OUT, PREP = Path(sys.argv[1]), Path(sys.argv[2]); dev = open(sys.argv[3]).read().strip().split(","); NV = int(sys.argv[4]) if len(sys.argv) > 4 else 10; NC = int(sys.argv[5]) if len(sys.argv) > 5 else 20
csv.field_size_limit(10 ** 8); V = {r["video_id"]: r for r in csv.DictReader(open(CF.EXEMPLARS / "tables/videos.csv"))}; C = collections.defaultdict(list)
for l in open(CF.EXEMPLARS / "tables/comments.jsonl"):
    c = json.loads(l)
    if c.get("comment_level", 0) == 0 and (c.get("text") or "").strip(): C[c["video_id"]].append((c["text"].strip()[:300], int(c.get("digg_count") or 0)))
lib = {u: {"caption": (V[u]["caption"] or "")[:300], "pub": float(V[u]["publish_time"] or 0), "comments": [[t, k] for t, k in sorted(cs, key=lambda x: -x[1])[:80]]}
       for u, cs in C.items() if u in V and len(cs) >= NC and u not in set(dev)}
U = sorted(lib); texts = [t for u in U for t, _ in lib[u]["comments"]]; print("library", len(U), "videos", len(texts), "comments", flush=True)
EN = embed(texts, batch=256); off = np.cumsum([0] + [len(lib[u]["comments"]) for u in U]); out = {}
for v in dev:
    st = bundle(v)["stimulus"]; pub = float(st.get("publish_time") or 0)
    if not pub: sys.exit(f"{v}: no publish_time")
    roots = json.load(open(PREP / f"{v}.json"))["roots"]; E = embed([r["note"] for r in roots]); S = E @ EN.T
    ok = [i for i, u in enumerate(U) if lib[u]["pub"] and lib[u]["pub"] < pub]; out[v] = {}
    for j in range(len(roots)):
        sc = [(np.sort(S[j, off[i]:off[i + 1]])[-NC:].mean(), i) for i in ok]; best = [i for _, i in sorted(sc, reverse=True)[:NV]]
        out[v][str(j)] = [[U[i], [int(k) for k in np.argsort(-S[j, off[i]:off[i + 1]])[:NC]]] for i in best]
    print(v, "as-of library", len(ok), flush=True)
OUT.mkdir(parents=True, exist_ok=True); json.dump(out, open(OUT / "exemplars.json", "w"))
json.dump({u: {"caption": lib[u]["caption"], "comments": lib[u]["comments"]} for u in U}, open(OUT / "lib.json", "w"), ensure_ascii=False); print("ok")
