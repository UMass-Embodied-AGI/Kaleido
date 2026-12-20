"""S1 perspective space: reaction = layer 1 (the reaction agent's list, grown here), reading = layer 2 (a key point with its comment
count), comment = leaf. No per-comment assignment.
  big loop over the parts (--parts, 5): part t's readings merge into the earlier ones (cosine >= .85, counts add) or are new; a new reading
           gets a reaction (reactions.assign; 0 = the general bucket, readings that fit nothing on the list).
  small loop after every part: an instruction-model agent (native tool calling, a new conversation per part, thinking off) sees the list with
           comment counts and the largest off-list readings; tools add_reactions (<= 12 per call), watch, search, finish_round. An added reaction
           is tried at once: the off-list readings are assigned to it and it is kept only with >= 3 comments; the result comes back as the tool
           result. The model ends the round (cap 8 calls).
  S2 input: general readings dropped; facility location over readings + leaf probes, up to 200 readings, count = weight (k200/).
The parts are sampled before and never see the space, so running the big loop after all sampling is the same as interleaving it.
Reads <run>/state, agent/reactions.json, kpa/samples/kpa_p*.json, kpa/points_emb.npz, kpa/probes_emb.npz.
Writes <run>/tree_state.json (space, readings, agent log per part; a restart resumes from the last part), tree.json, k200/<v>.json.
python -m kaleido.s1.tree_agent --run <dir> --lm <url spec> --tool-urls <url spec> --vids a,b [--parts 5]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, os, time
import numpy as np
from kaleido.s1 import reactions as RX
from kaleido.s1.common import Chat, stim
from kaleido.s1.agent import Agent, Pool, Tool, run, urls
from kaleido.s1.react_agent import watch, search, near, keys, PARAM
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--vids", default=""); ap.add_argument("--lm", required=True); ap.add_argument("--tool-urls", required=True); ap.add_argument("--parts", type=int, default=5); ap.add_argument("--merge", type=float, default=.85); ap.add_argument("--conc", type=int, default=120); ap.add_argument("--min-comments", type=int, default=3); ap.add_argument("--window", type=int, default=120); ap.add_argument("--k", type=int, default=200); A = ap.parse_args()
O = Path(A.run); J = lambda p: json.load(open(p)); V = A.vids.split(",") if A.vids else sorted(p.stem for p in (O / "state").glob("*.json"))
TD = J(O / "agent/reactions.json"); CARD = {v: J(O / "state" / f"{v}.json")["card"] for v in V}; ov = lambda v: CARD[v].get("overall", "")
K = [J(O / f"kpa/samples/kpa_p{t}.json") for t in range(1, A.parts + 1)]; z = np.load(O / "kpa/points_emb.npz", allow_pickle=True); PE = dict(zip(z["texts"], z["emb"]))
u = lambda a: a / np.maximum(1e-9, np.linalg.norm(a, axis=-1, keepdims=True))
ch = Chat(A.lm, concurrency=int(os.environ.get('KALEIDO_CHAT_CONC', '1000')))
SYS = """You keep the list of reactions for one short video's comment section: the things in the video, or the outside things, that the comments are ABOUT. A reaction is a short noun phrase: a person, an animal, an object, an action, a moment, a line, a place, an event, one aspect of the video, or a concrete outside reference. Not how people feel or what they claim, and never a broad category. Simulated comments keep arriving in batches; each is summarised into viewpoints, and viewpoints are sorted onto your list.
You have tools. You decide what to do, in what order, and when this round is done."""
TASK = """Video: {overall}

Batch {t} of {T} has just been sorted onto your list.

Your list now (number of comments on each):
{known}

Viewpoints that fit nothing on the list ({n} in all, {c} comments, the {m} largest shown, comments in brackets):
{items}

Many of these say nothing specific (only emoji, laughter, tagging, vague praise) and belong on no list. Add a reaction only when several of these viewpoints are about one concrete thing the list lacks. A list with few, clearly different reactions that holds most comments is better than a long one. It is normal to add nothing, especially in later batches.
Each reaction you add is tried at once: the tool reports how many comments it takes, and one that takes fewer than {mc} is thrown away. You may look at the video or look things up if a viewpoint is unclear. Call finish_round when you are done with this batch."""
async def grow_agent(v, t, T, tree, rd, pool, log):
    gen = lambda: [r for r in rd if r["f"] == 0]; ctx = {"v": v, "dur": float(stim(v)["duration"]), "posted": stim(v)["posted"], "images": 0, "audios": 0, "watched": [], "searches": 0, "asked": {}, "list": {x: 0 for x in tree}, "tok_in": 0}
    added, rej = [], []
    async def add(a, c):
        items = a.get("items")
        if not isinstance(items, list) or not items: return "items must be a non-empty list of reaction names.", False
        names = [str(x.get("name", "") if isinstance(x, dict) else x).strip() for x in items]; names = [n for n in names if n][:12]; cand = []; dup = []
        heads = {}
        for y in tree:
            for k in keys(y): heads[k] = heads.get(k, 0) + 1
        for n in names:
            y = near(n, tree + cand)
            if y is not None: dup.append(n); continue
            if any(heads.get(k, 0) >= 4 for k in keys(n)): dup.append(n); continue
            cand.append(n)
            for k in keys(n): heads[k] = heads.get(k, 0) + 1
        if not cand: return "Nothing tried: nearly the same as what is listed or the same pattern: " + "; ".join(dup[:6]) + ". Add something really different, or call finish_round.", False
        idx = [i for i, r in enumerate(rd) if r["f"] == 0]; L, _ = await RX.assign(ch, {v: [rd[i]["note"] for i in idx]}, {v: [[f, 1.] for f in cand]}, ov, "note"); got = np.zeros(len(cand) + 1)
        for i, l in zip(idx, L[v]): got[l] += rd[i]["count"]
        keep = {}; msg = []
        for j, n in enumerate(cand, 1):
            if got[j] >= A.min_comments: tree.append(n); keep[j] = len(tree); added.append(n); msg.append(f"{n}: kept, {int(got[j])} comments")
            else: rej.append(n); msg.append(f"{n}: thrown away, {int(got[j])} comments")
        for i, l in zip(idx, L[v]):
            if l in keep: rd[i]["f"] = keep[l]
        g = gen(); tail = f" Still not on the list: {len(g)} viewpoints, {sum(r['count'] for r in g)} comments."
        return "; ".join(msg) + "." + tail + (" Not tried: " + "; ".join(dup[:4]) + "." if dup else ""), False
    async def fin(a, c): return "Done.", True
    TOOLS = [Tool("add_reactions", "Try new reactions, at most 12 per call. Send only new ones.", PARAM({"items": {"type": "array", "items": {"type": "string", "description": "short noun phrase"}}}, ["items"]), add),
             Tool("watch", "Look at one part of the video: every frame at 1 fps and its sound, at most 10 seconds per call.", PARAM({"start": {"type": "number"}, "end": {"type": "number"}}, ["start", "end"]), watch),
             Tool("search", "Look up outside knowledge as it stood before the video was posted. source: wikipedia (query = article title), urbandictionary (query = term).", PARAM({"source": {"type": "string", "enum": ["wikipedia", "urbandictionary"]}, "query": {"type": "string"}}, ["source", "query"]), search),
             Tool("finish_round", "End this batch. Adding nothing is allowed.", PARAM({"reason": {"type": "string"}}, []), fin)]
    from kaleido import domain as DM
    agent = Agent(system=SYS, tools=DM.tools(TOOLS), max_turns=8, max_tokens=800, think_first=False, force_after_text=True, max_context=45000, nudge="Continue with the tools: add_reactions, or finish_round if you are done with this batch.")
    g = sorted(gen(), key=lambda r: -r["count"]); cnt = np.zeros(len(tree) + 1)
    for r in rd: cnt[r["f"]] += r["count"]
    o = np.argsort(-cnt[1:]); known = "\n".join(f"- {tree[i]} ({int(cnt[i + 1])})" for i in o); first = TASK.format(overall=ov(v), t=t, T=T, known=known or "(empty)", n=len(g), c=sum(r["count"] for r in g), m=min(A.window, len(g)), items="\n".join(f"- {r['note'][:140]} [{r['count']}]" for r in g[:A.window]) or "(none)", mc=A.min_comments)
    try: tr = await run(agent, pool, first, ctx)
    except Exception as e: tr = {"turns": [], "ended": "error", "seconds": 0, "error": str(e)[:300]}; print("AGERR", v, str(e)[:160], flush=True)
    names = [k["name"] for x in tr["turns"] for k in x["calls"]]; log.append({"t": t, "ended": tr["ended"], "turns": len(tr["turns"]), "added": added, "rejected": rej, "calls": names, "text": [x.get("text", "")[:300] for x in tr["turns"]][:3], "reason": [k["args"].get("reason", "") for x in tr["turns"] for k in x["calls"] if k["name"] == "finish_round" and isinstance(k.get("args"), dict)]})
def k200(tree, rd):
    """S2 input: general readings dropped, facility location over readings + leaf probes, up to A.k readings, count = weight"""
    PZ = np.load(O / "kpa/probes_emb.npz"); D = O / "k200"; D.mkdir(exist_ok=True); n = []
    for v in V:
        r_ = [r for r in rd[v] if r["f"] != 0] or list(rd[v])   # every reading general: keep them all
        E = u(np.array([PE[r["note"]] for r in r_]).reshape(len(r_), PZ[v].shape[1])); sel = RX.fl_select(E, np.concatenate([E, u(PZ[v])]), A.k)
        json.dump({"roots": [{"id": i, "note": r_[j]["note"], "count": max(1, int(r_[j]["count"])), "src": "kpa", "pool_id": j, "focus": r_[j]["f"], "ex": []} for i, j in enumerate(sel)]}, open(D / f"{v}.json", "w"), ensure_ascii=False); n.append(len(sel))
    json.dump({v: tree[v] for v in V}, open(O / "tree.json", "w"), ensure_ascii=False)
    print("k200 readings per video", round(float(np.mean(n)), 1), "min", min(n), flush=True)
async def main():
    tree = {v: [f for f, _ in TD[v] if not f.startswith(RX.GENS)] for v in V}; rd = {v: [] for v in V}; merged = {v: 0 for v in V}; log = {v: [] for v in V}; first = {v: len(tree[v]) for v in V}; t0 = time.time()
    pool = Pool(A.tool_urls); sem = asyncio.Semaphore(A.conc); done = 0; sf = O / "tree_state.json"
    if sf.exists():
        s = J(sf); tree, rd, merged, log, first = s["tree"], s["readings"], s["merged"], s["log"], s["first"]; done = s["done_big"]; print("resume from part", done, flush=True)
    for t in range(done, A.parts):
        new = {}
        for v in V:
            new[v] = []; E = u(np.array([PE[r["note"]] for r in rd[v]])) if rd[v] else None
            for p, c in zip(K[t][v]["points"], K[t][v]["counts"]):
                if c <= 0: continue
                e = u(PE[p])
                if E is not None and len(E):
                    s_ = E @ e; j = int(s_.argmax())
                    if s_[j] >= A.merge: rd[v][j]["count"] += int(c); merged[v] += 1; continue
                rd[v].append({"note": p, "count": int(c), "f": 0}); new[v].append(len(rd[v]) - 1); E = u(np.array([PE[r["note"]] for r in rd[v]]))
        L, miss = await RX.assign(ch, {v: [rd[v][i]["note"] for i in new[v]] for v in V}, {v: [[f, 1.] for f in tree[v]] for v in V}, ov, "note")
        for v in V:
            for i, l in zip(new[v], L[v]): rd[v][i]["f"] = l
        gm = lambda v: sum(r["count"] for r in rd[v] if r["f"] == 0) / max(1, sum(r["count"] for r in rd[v]))
        print(f"part {t + 1} new {np.mean([len(new[v]) for v in V]):.1f} total {np.mean([len(rd[v]) for v in V]):.1f} miss {miss[0]} general {np.mean([gm(v) for v in V]):.3f} {time.time() - t0:.0f}s", flush=True)
        async def one(v):
            async with sem: await grow_agent(v, t + 1, A.parts, tree[v], rd[v], pool, log[v])
        await asyncio.gather(*(one(v) for v in V)); e = [log[v][-1] for v in V]
        print(f"  agent {t + 1}: reactions {np.mean([len(tree[v]) for v in V]):.2f} general {np.mean([gm(v) for v in V]):.3f} added {np.mean([len(x['added']) for x in e]):.2f} rejected {np.mean([len(x['rejected']) for x in e]):.2f} turns {np.mean([x['turns'] for x in e]):.2f} watch {sum(x['calls'].count('watch') for x in e)} search {sum(x['calls'].count('search') for x in e)} added nothing {np.mean([not x['added'] for x in e]):.2f} {time.time() - t0:.0f}s", flush=True)
        json.dump({"tree": tree, "readings": rd, "merged": merged, "log": log, "done_big": t + 1, "first": first}, open(O / "tree_state.tmp", "w"), ensure_ascii=False); (O / "tree_state.tmp").replace(sf)
    k200(tree, rd)
    n = [len(tree[v]) for v in V]; print("TREE_DONE reactions", round(float(np.mean(n)), 2), "range", min(n), max(n), "first list", round(float(np.mean(list(first.values()))), 2), "readings", round(float(np.mean([len(rd[v]) for v in V])), 1), "general", round(float(np.mean([sum(r["count"] for r in rd[v] if r["f"] == 0) / max(1, sum(r["count"] for r in rd[v])) for v in V])), 3), dict(ch.st), f"{time.time() - t0:.0f}s", flush=True)
if __name__ == "__main__": asyncio.run(main())
