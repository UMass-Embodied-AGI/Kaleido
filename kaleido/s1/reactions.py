"""S1 reaction helpers of the perspective space: assign (instruction model; readings -> the reaction they are about, 0 = general), select (the
read-out order: next comment from the reaction furthest below its share, inside it the largest facility-location gain), fl_select (facility
location), and the leaf embeddings: python -m kaleido.s1.reactions embed --run <run> --vids a,b -> <run>/leaf_emb.npz (GPU)"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, random
import numpy as np
J = lambda p: json.load(open(p))
GEN = "general reactions with no specific focus (pure emoji, laughter, tagging friends, vague praise)"; GENS = "general reactions"
LAB = """A short video: {overall}
What comments under it may be about (numbered):
{foci}

For each {kind} below give "f": the number of the thing above it is about, or 0 if it is about none of them or about nothing specific. Give 0 also to {kind}s with no specific content: only emoji, laughter, hashtags, tagging people, or vague praise or feeling ("so cute", "I'm crying", "good", "love this"), even when they might be meant for one of the things.
{kinds}:
{items}
Return JSON {{"labels": [{{"i": <number>, "f": <number>}}, ...]}} with one entry per item. ONLY the JSON."""
class Cover:
    """greedy facility location over the leaves idx of one reaction"""
    def __init__(s, E, idx): s.S = np.clip(E[idx] @ E[idx].T, 0, None); s.idx = list(idx); s.best = np.zeros(len(idx)); s.used = np.zeros(len(idx), bool)
    def next(s):
        g = np.maximum(s.S, s.best[None, :]).sum(1) - s.best.sum(); g[s.used] = -1; j = int(g.argmax()); s.used[j] = True; s.best = np.maximum(s.best, s.S[j]); return s.idx[j]
    def left(s): return not s.used.all()
def select(E, L, w, k):
    """E unit leaf embeddings, L labels, w = W(...): indices of k leaves in reading order"""
    L = np.asarray(L); bs = {f: Cover(E, np.where(L == f)[0]) for f in range(len(w)) if (L == f).any()}; got = np.zeros(len(w)); out = []
    for t in range(min(k, len(L))):
        c = [f for f, b in bs.items() if b.left()]; f = max(c, key=lambda f: w[f] * (t + 1) - got[f]); out.append(bs[f].next()); got[f] += 1
    return out
def fl_select(C, Q, n):
    S = np.clip(C @ Q.T, 0, None); best = np.zeros(len(Q)); sel = []
    for _ in range(min(n, len(C))):
        g = np.maximum(S, best[None, :]).sum(1) - best.sum(); g[sel] = -1; j = int(g.argmax()); sel.append(j); best = np.maximum(best, S[j])
    return sel
async def assign(ch, items_by_v, TDJ, overall, kind):
    out = {v: [0] * len(xs) for v, xs in items_by_v.items()}; miss = [0, 0]
    async def batch(v, lo):
        fl = [f for f, _ in TDJ[v] if not f.startswith(GENS)]; xs = items_by_v[v][lo:lo + 30]; got = 0
        j = await ch.json([{"role": "user", "content": LAB.format(overall=overall(v), foci="\n".join(f"{i + 1}. {f}" for i, f in enumerate(fl)), kind=kind, kinds=kind.capitalize() + "s", items="\n".join(f"{i + 1}. {t[:200]}" for i, t in enumerate(xs)))}], ("labels",), max_tokens=1500, temperature=0)
        for x in (j or {}).get("labels", []):
            try: i, f = int(x["i"]) - 1, int(x.get("f", 0))
            except Exception: continue
            if 0 <= i < len(xs) and 0 <= f <= len(fl): out[v][lo + i] = f; got += 1
        miss[0] += len(xs) - got; miss[1] += len(xs)
    await asyncio.gather(*(batch(v, lo) for v, xs in items_by_v.items() for lo in range(0, len(xs), 30))); return out, miss
def embed(A, O, VIDS):
    from kaleido.common import embed as emb
    P = J(O / "kpa/samples/pool.json"); tx = sorted({t for v in VIDS for t in P[v]}); np.savez(O / "leaf_emb.npz", texts=np.array(tx, dtype=object), emb=emb(tx, batch=64)); print("leaf embeddings", len(tx), flush=True)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["embed"]); ap.add_argument("--run", required=True); ap.add_argument("--vids", required=True)
    A = ap.parse_args(); O = Path(A.run); embed(A, O, A.vids.split(","))
