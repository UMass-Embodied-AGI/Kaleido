"""Embeddings of every sampled comment of a run (samples/samples_*.json) -> <dir>/probes_emb.npz. GPU.
python -m kaleido.s1.embed_probes <run>/kpa"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json, glob, numpy as np
from kaleido.common import embed
for run in sys.argv[1:]:
    S = [json.load(open(f)) for f in sorted(glob.glob(run + "/samples/samples_*.json"))]
    out = {v: embed(list(dict.fromkeys(c.strip() for s in S for c in s[v] if c.strip())), batch=256, max_length=64) for v in S[0]}
    np.savez_compressed(run + "/probes_emb.npz", **out); print(run, "embedded", sum(len(x) for x in out.values()), flush=True)
