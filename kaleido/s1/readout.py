"""S1 read-out (the K-comment S1 sample: first K of draws_200.json). Every sampled comment of the parts takes the reaction of its nearest
reading (embedding cosine); comments on general readings leave; reactions.select draws the first 320 (next comment from the reaction furthest
below its share of reading counts, inside it the largest facility-location gain). The instruction model then marks the ones with no specific
content (only emoji, laughter, hashtags, tags, vague praise or feeling); those leave, the rest keep their order, the first 200 are kept.
Reads <run>/tree_state.json, kpa/samples/samples_p*.json, leaf_emb.npz, kpa/points_emb.npz, state/.
python -m kaleido.s1.readout --run <dir> --lm <url spec> --vids a,b [--parts 5]  ->  <run>/draws_200.json"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, os
import numpy as np
from kaleido.s1 import reactions as RX
from kaleido.s1.common import Chat
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--vids", default=""); ap.add_argument("--lm", required=True); ap.add_argument("--parts", type=int, default=5); ap.add_argument("--pool", type=int, default=320); ap.add_argument("--k", type=int, default=200); A = ap.parse_args()
O = Path(A.run); J = lambda p: json.load(open(p)); V = A.vids.split(",") if A.vids else sorted(p.stem for p in (O / "state").glob("*.json")); s = J(O / "tree_state.json"); rd = s["readings"]; tree = s["tree"]
z = np.load(O / "kpa/points_emb.npz", allow_pickle=True); PE = dict(zip(z["texts"], z["emb"])); z2 = np.load(O / "leaf_emb.npz", allow_pickle=True); EM = dict(zip(z2["texts"], z2["emb"]))
u = lambda a: a / np.maximum(1e-9, np.linalg.norm(a, axis=-1, keepdims=True)); OV = {v: J(O / "state" / f"{v}.json")["card"].get("overall", "") for v in V}
P = {v: [] for v in V}
for t in range(1, A.parts + 1):
    S_ = J(O / f"kpa/samples/samples_p{t}.json")
    for v in V: P[v] += S_[v]
CHK = """Comments from under a short video ({overall}).
For each comment give "g": 1 if it has no specific content: only emoji, laughter, hashtags, tagging people, or vague praise or feeling ("so cute", "I'm crying", "good", "love this", "omg"); 0 if it says anything about something particular in the video or outside it.
Comments:
{items}
Return JSON {{"labels": [{{"i": <number>, "g": 0 or 1}}, ...]}} with one entry per comment. ONLY the JSON."""
async def main():
    ch = Chat(A.lm, concurrency=int(os.environ.get('KALEIDO_CHAT_CONC', '1000'))); cand = {}
    for v in V:
        E = u(np.array([EM[x] for x in P[v]])); Rm = u(np.array([PE[r["note"]] for r in rd[v]])); lab = np.array([rd[v][int(i)]["f"] for i in (E @ Rm.T).argmax(1)])
        n = len(tree[v]); c = np.zeros(n + 1)
        for r in rd[v]: c[r["f"]] += r["count"]
        w = np.concatenate([[0.], c[1:] / max(1, c[1:].sum())]); ix = np.where(lab != 0)[0]; sel = RX.select(E[ix], lab[ix], w, A.pool); cand[v] = [P[v][int(ix[i])] for i in sel]
    async def check(v, lo):
        xs = cand[v][lo:lo + 30]; j = await ch.json([{"role": "user", "content": CHK.format(overall=OV[v][:300], items="\n".join(f"{i + 1}. {x[:200]}" for i, x in enumerate(xs)))}], ("labels",), max_tokens=1500, temperature=0); g = set()
        for y in (j or {}).get("labels", []):
            try:
                if int(y.get("g", 0)) == 1: g.add(lo + int(y["i"]) - 1)
            except Exception: pass
        return v, g
    res = await asyncio.gather(*(check(v, lo) for v in V for lo in range(0, len(cand[v]), 30))); G = {v: set() for v in V}
    for v, g in res: G[v] |= g
    out = {v: [x for i, x in enumerate(cand[v]) if i not in G[v]][:A.k] for v in V}; json.dump(out, open(O / "draws_200.json", "w"), ensure_ascii=False)
    print("draws", len(V), "content-free among the first 100 candidates", round(float(np.mean([sum(i in G[v] for i in range(100)) for v in V])), 2), "kept per video", round(float(np.mean([len(out[v]) for v in V])), 1), dict(ch.st), flush=True)
asyncio.run(main())
