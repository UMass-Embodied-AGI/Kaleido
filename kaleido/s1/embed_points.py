"""Embeddings of every key point (count > 0) of a run's parts (kpa/samples/kpa_p*.json) -> <run>/kpa/points_emb.npz (texts, emb). GPU.
python -m kaleido.s1.embed_points <run>"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json, glob
import numpy as np
from kaleido.common import embed
for run in sys.argv[1:]:
    K = [json.load(open(f)) for f in sorted(glob.glob(run + "/kpa/samples/kpa_p*.json"))]
    T = sorted({p for k in K for v in k for p, c in zip(k[v]["points"], k[v]["counts"]) if c > 0}); E = np.asarray(embed(T), dtype=np.float32)
    np.savez(run + "/kpa/points_emb.npz", texts=np.array(T, dtype=object), emb=E); print(run, "points embedded", len(T), flush=True)
