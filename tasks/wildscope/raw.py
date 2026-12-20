"""The 10 readings of a WildSCOPE S1 run (k200 first 10 = facility-location order, sorted by reading count), each with the raw S1 comment
nearest to it (embedding cosine) among the post's sampled comments -> <run>/gen_s1raw_<split>.json (the writer's examples). No model call.
python tasks/wildscope/raw.py <run dir>"""
import json, sys
from pathlib import Path
import numpy as np
O = Path(sys.argv[1]); SPLIT = (O / "split.txt").read_text().strip(); u = lambda a: a / np.maximum(1e-9, np.linalg.norm(a, axis=-1, keepdims=True))
P = json.load(open(O / "kpa/samples/pool.json")); z = np.load(O / "leaf_emb.npz", allow_pickle=True); EM = dict(zip(z["texts"], z["emb"]))
z2 = np.load(O / "kpa/points_emb.npz", allow_pickle=True); PE = dict(zip(z2["texts"], z2["emb"])); out = {}
for v in P:
    R = sorted(json.load(open(O / "k200" / f"{v}.json"))["roots"][:10], key=lambda r: -r["count"]); cs = list(dict.fromkeys(P[v])); E = u(np.array([EM[c] for c in cs]))
    Q = u(np.array([PE[r["note"]] for r in R])); out[v] = [cs[i] for i in (Q @ E.T).argmax(1)]
json.dump(out, open(O / f"gen_s1raw_{SPLIT}.json", "w"), ensure_ascii=False, indent=1); print("threads", len(out), "responses/thread", round(float(np.mean([len(x) for x in out.values()])), 2))
