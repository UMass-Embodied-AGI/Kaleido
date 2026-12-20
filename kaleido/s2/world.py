"""Stage II, population simulation. Each selected reading of the Stage I run (k200/<vid>.json: note, comment count) is a viewer group; pi_0 =
count share. Six arrival bins (0-1h, 1-3h, 3-8h, 8-24h, 1-3d, 3d+) with the arrival shares --arr. Before the first bin the readers say how
much each group wants to post on the empty section. In one bin:
  writers  80 in all, split over the bins by --arr; a writer's group ~ pi_t x (post intent + .1), at most 3 comments per group. Gemma base
           (--base) continues the writer page (kaleido/s1/page.py): the group's exemplar videos posted earlier with their real comments
           (kaleido/s2/exemplars.py), the card, the Whisper transcript, the group's focus and reading (--reactions), a like tag.
  readers  the visible list (top 20 by likes + 20 newest) goes to the instruction model, GROUPS_PER_CALL groups per call: which comments
           each group likes and how many still want to post (0-3). likes += reader mass x pi_j; newcomers enter with pi_0.
out: <out>/trace/<vid>.json (per-bin state), <out>/sections.jsonl (comments by likes, at most one per group first)
python -m kaleido.s2.world --out <dir> --lm <it url spec> --base <base url spec> --exemplars <dir> --prep <S1>/k200 --state <S1>/state
       --reactions <S1>/tree.json --vids a,b [--seed 0]   (scripts/main/s2.sh)"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, os, random
import numpy as np
from kaleido.s1.common import Chat, card_text, transcript, platform
from kaleido.s1 import page as PG
GB = None; EX, LIB = {}, {}; RX = {}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--lm", required=True); ap.add_argument("--vids", required=True)
ap.add_argument("--base", required=True, help="Gemma-4-12B base servers (url[,url] | @file)")
ap.add_argument("--exemplars", required=True, help="dir with exemplars.json / lib.json of kaleido/s2/exemplars.py; the page shows, per group, the as-of library videos whose real comments are nearest the reading")
ap.add_argument("--prep", required=True, help="the Stage I run's k200/ (the readings that become groups)")
ap.add_argument("--state", required=True, help="the Stage I run's state/ (cards)")
ap.add_argument("--reactions", required=True, help="tree.json of the Stage I run; the writer page names the group's focus and its reading")
ap.add_argument("--arr", default=".045,.042,.077,.167,.186,.483", help="six comma-separated arrival shares (default: the paper's, from the exemplar videos' top-level comments)")
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args(); RX = json.load(open(A.reactions)); OUT = Path(A.out); (OUT / "trace").mkdir(parents=True, exist_ok=True)
BINS = ["0-1h", "1-3h", "3-8h", "8-24h", "1-3d", "3d+"]; ARR = np.array([float(x) for x in A.arr.split(",")])
WRITERS, CAP, N_TOP, N_NEW, GROUPS_PER_CALL, EPS, SCALE = 80, 3, 20, 20, 25, .1, 100000
NO_MEMORY = "(the video was just posted)"   # the reader prompt's memory slot; the paper runs without memory notes
GROUP_SYS = "You simulate groups of {platform} viewers reading a video's comment section. Answer for each group as its members would act."
GROUP_U = """{card}

What has happened in the comment section so far (simulation memory):
{memory}

Now: {tl} after posting. The comment section as {platform} shows it now (id | likes | posted | text):
{visible}

Viewer groups arriving now. Each group is the people who see the video this way (id: what they think or want to say):
{groups}

For each group, as its members scroll the comments above:
- like: ids of the visible comments most of them would like (0-3 ids, [] if none fits them)
- post: how many of them still want to post their own comment after reading these: 0 none (it is already said, they just like it), 1 a few, 2 some, 3 many
- move: id of a visible comment that would win part of this group over to its view, or null
Return JSON {{"g<id>": {{"like": [...], "post": <0-3>, "move": <id or null>}}, ...}} with one entry for EVERY group. ONLY the JSON."""
def readout(env, v):
    """sections.jsonl row: the simulated comments by likes, the most-liked comment of each group first"""
    s = sorted(env, key=lambda c: -c["likes"])
    first = [c for i, c in enumerate(s) if c["root"] not in {d["root"] for d in s[:i]}]; ks = {c["k"] for c in first}; s = first + [c for c in s if c["k"] not in ks]
    return {"pid": v, "system": "kaleido", "seed": A.seed, "comments": [{"text": c["text"], "like": int(round(c["likes"])), "node": c["root"], "bin": c["bin"]} for c in s]}
def ago(b): return BINS[b]
def visible(env):
    """the platform's list: top N_TOP by likes (ties: earlier first), then up to N_NEW newest not shown yet"""
    top = sorted(env, key=lambda c: (-c["likes"], c["bin"], c["k"]))[:N_TOP]; ids = {c["k"] for c in top}
    new = [c for c in sorted(env, key=lambda c: (-c["bin"], -c["k"])) if c["k"] not in ids][:N_NEW]
    return top + new
def fmt_likes(x): x = int(round(x)); return f"{x / 1000:.1f}k".replace(".0k", "k") if x >= 1000 else str(x)
def write_page(p, v, note):
    """writer page from the page with no angle line (it ends in "\\nComments:\\n"): the transcript after the card, then the group's note"""
    head = p[:-len("\nComments:\n")] + f"\n\nTranscript (Whisper, may contain errors):\n{transcript(v)[:4000]}"
    return head + f"\n(The comments below react to: {note})\nComments:\n"
async def group_step(lm, v, card, memory, tl, vis, roots, gids):
    """{root id: {"like": [comment k], "post": 0-3, "move": comment k | None}} for the groups gids"""
    vl = "\n".join(f'c{c["k"]} | {fmt_likes(c["likes"])} | {ago(c["bin"])} | {c["text"][:220]}' for c in vis) or "(no comments yet)"
    kset = {c["k"] for c in vis}; out = {}
    async def call(part):
        gl = "\n".join(f'g{j}: {roots[j]["note"]}' for j in part)
        u = GROUP_U.format(platform=platform(v), card=card, memory=memory, tl=tl, visible=vl, groups=gl)
        r = await lm.json([{"role": "system", "content": GROUP_SYS.replace("{platform}", platform(v))}, {"role": "user", "content": u}], tuple(f"g{j}" for j in part), max_tokens=2500, temperature=.5, need=())
        for j in part:
            x = r.get(f"g{j}") or {}
            if not isinstance(x, dict): x = {}   # a malformed reader reply (a list) counts as no reply instead of crashing the run
            def cid(s):
                try: k = int(str(s).lstrip("cC")); return k if k in kset else None
                except Exception: return None
            like = [k for k in (cid(s) for s in (x.get("like") or [])[:3] if s is not None) if k is not None] if isinstance(x.get("like"), list) else []
            try: post = int(x.get("post", 1))
            except Exception: post = 1
            out[j] = {"like": like, "post": min(3, max(0, post)), "move": cid(x.get("move")) if x.get("move") not in (None, "null", "") else None, "ok": bool(x)}
    await asyncio.gather(*(call(gids[i:i + GROUPS_PER_CALL]) for i in range(0, len(gids), GROUPS_PER_CALL)))
    return out
async def section(lm, v):
    if (OUT / "trace" / f"{v}.json").exists():   # resume: a finished video is read back from its trace
        return readout(json.load(open(OUT / "trace" / f"{v}.json"))["env"], v)
    P = json.load(open(Path(A.prep) / f"{v}.json")); roots = P["roots"]; n = len(roots); CS = json.load(open(Path(A.state) / f"{v}.json"))
    card = card_text(v, CS["card"]); rng = random.Random(f"meso/{A.seed}/{v}")
    pi0 = np.array([r["count"] for r in roots], float); pi0 /= pi0.sum(); pi = pi0.copy(); cum = 0.0
    W = np.maximum(1, np.round(WRITERS * ARR / ARR.sum())).astype(int); used = {}; env = []; trace = []
    G0 = await group_step(lm, v, card, NO_MEMORY, "0-1h", [], roots, list(range(n)))   # before anything is posted: how much each group wants to comment
    post = np.array([G0[j]["post"] if j in G0 else 1 for j in range(n)], float)
    for b in range(len(BINS)):
        # writers of this bin
        posts = []
        for _ in range(W[b]):
            w = pi * (post + EPS) * (np.array([used.get(j, 0) for j in range(n)]) < CAP)
            if w.sum() <= 0: break
            j = rng.choices(range(n), weights=w)[0]; used[j] = used.get(j, 0) + 1; posts.append(j)
        async def gwrite(j, lb, sd):   # one continuation of the group's writer page
            r = random.Random(sd); note = roots[j]["note"]
            if roots[j].get("focus"): note = f'{[n for n in (x if isinstance(x, str) else x[0] for x in RX[v]) if not n.startswith("general reactions")][roots[j]["focus"] - 1]} ({note})'
            sp = {"shots": {u: {"caption": LIB[u]["caption"], "comments": [LIB[u]["comments"][i] for i in ix]} for u, ix in EX[v][str(j)]}, "pools": {v: {"ret": [[u, 0] for u, _ in EX[v][str(j)]]}}}
            p, ex = PG.page(sp, v, CS["card"], "related", None, r, nv=99, nc=99); p = write_page(p, v, note)   # every listed exemplar video and comment
            cands = [c for c in (PG.keep(t, ex) for t in await GB.complete(p + f"[{PG.bucket_likes(lb, r)} likes]", 1, 100, ["\n"], r.randrange(2**31))) if c]
            return cands[0] if cands else ""
        def job(j):   # same rng draws, same order as the paper run: likes bucket, seed
            lk = rng.choice(['10-99', '100-999', '1k+'])
            return gwrite(j, lk, rng.randrange(2**31))
        texts = await asyncio.gather(*(job(j) for j in posts)) if posts else ()
        for j, t in zip(posts, texts):
            if t: env.append({"k": len(env), "root": j, "bin": b, "text": t, "likes": 0.0})
        # readers of this bin
        vis = visible(env)
        G = await group_step(lm, v, card, NO_MEMORY, BINS[b], vis, roots, list(range(n)))
        byk = {c["k"]: c for c in env}; cum += ARR[b]
        for j, g in G.items():
            for k in g["like"]: byk[k]["likes"] += SCALE * ARR[b] * pi[j]
        post = np.array([G[j]["post"] if j in G else 1 for j in range(n)], float)
        nxt = ARR[b + 1] if b + 1 < len(BINS) else 0.0
        pi = (cum * pi + nxt * pi0) / (cum + nxt); pi /= pi.sum()
        ok = float(np.mean([g["ok"] for g in G.values()]))
        top = sorted(env, key=lambda c: -c["likes"])[:8]
        trace.append({"bin": BINS[b], "writers": posts, "groups": {str(j): {"like": g["like"], "post": g["post"]} for j, g in G.items()}, "ok_rate": ok, "pi_top": [[int(j), float(pi[j])] for j in np.argsort(-pi)[:20]],
                      "post_mean": float(post.mean()), "top": [[c["k"], c["root"], round(c["likes"], 1)] for c in top]})
        print(v, BINS[b], f"env {len(env)} ok {ok:.2f} post {post.mean():.2f}", flush=True)
    json.dump({"vid": v, "pi0": pi0.tolist(), "pi_final": pi.tolist(), "env": env, "trace": trace}, open(OUT / "trace" / f"{v}.json", "w"), ensure_ascii=False)
    return readout(env, v)
async def main():
    global GB
    vids = A.vids.split(","); lm = Chat(A.lm, int(os.environ.get("KALEIDO_IT_CONC", 64))); GB = PG.Base(A.base)
    EX.update(json.load(open(Path(A.exemplars) / "exemplars.json"))); LIB.update(json.load(open(Path(A.exemplars) / "lib.json")))
    res = await asyncio.gather(*(section(lm, v) for v in vids))
    with open(OUT / "sections.jsonl", "w") as f:
        for r in res: f.write(json.dumps(r, ensure_ascii=True) + "\n")   # ascii: a comment can hold U+2028, which the bench splits on
    print("done", len(res), dict(lm.st), "base", dict(GB.st), "clean", dict(PG.CLEAN), "copied", PG.COPIES["copied"], flush=True)
asyncio.run(main())
