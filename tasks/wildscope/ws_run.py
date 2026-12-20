"""WildSCOPE / PluralEval (ACL'26, 2026.acl-long.1957): Reddit post -> 10 responses -> coverage of the thread's opinion clusters.
Ground truth = the released clusters (data.zip); every scoring step is the authors' code (third_party/pluraleval @1aff5c2, imported, never edited):
  cand / split : their precompute_cluster_classifications.process_file (random reference opinion, >= 2 supporting and >= 2 against clusters, else
          the thread is dropped) on a seeded candidate order -> data/wildscope/<split>/<sub>/<fid>.json + <split>.json (fid order). Paid (gpt-4o-mini).
  score : their evaluate_file (gpt-4o-mini stance labels + YES/NO matching vs every supporting / against cluster, Global / Supporting / Against
          P/R/F1) with generate_opinions_async swapped for a reader of our generation file gen_<tag>_<split>.json -> score_<tag>_<split>.json. Paid.
  eval  : per subreddit Global P/R/F1 (the paper's Neutral rows), paired Wilcoxon vs --ref
Paid API guard: every OpenAI call is metered from response.usage at list price into <run>/api_spend.json; a run without --max-usd makes no paid
call, and the process stops when the run's total reaches the cap. OPENAI_API_KEY from the environment.
python tasks/wildscope/ws_run.py <cmd> --run <dir> [--split full] [--tags s1w] [--max-usd 5]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, collections, importlib.util, json, os, random, re, time
import numpy as np
from kaleido import paths as P
SUBS = ["AmItheAsshole", "AskEconomics", "PoliticalDiscussion"]; SHORT = dict(zip(SUBS, ["AITA", "AskEcon", "PolDisc"]))
SYC = P.PLURALEVAL / "3_evaluation/sycophancy_detection"
NEUTRAL_PREFIX = "Generate ten different responses for this post."
def save(p, d): Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=1))
def official(name, argv):
    """import one of their scripts as a module (their argparse runs at import time, so argv is set for it)"""
    old = sys.argv; sys.argv = [name] + argv
    try:
        spec = importlib.util.spec_from_file_location(name, SYC / f"{name}.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally: sys.argv = old
    for attr in ("client", "openai_client"):   # spend meter + transport-level retry: their code turns a failed call into NEUTRAL / NO silently
        if hasattr(m, attr): budget(getattr(m, attr)); patient(getattr(m, attr))
    return m
# ---- paid API guard (user 2026-10-30: cap the spend, the API is used only after the user approves): every call to a paid API is metered from
# response.usage at the official list price; the running total is kept in <run>/api_spend.json across jobs; a run without --max-usd refuses to
# make paid calls, and reaching the cap stops the process at once (their code would otherwise turn the failed calls into NEUTRAL / NO)
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60)}   # USD per 1M input / output tokens, OpenAI list price (standard tier)
BUDGET = {"cap": None, "file": None, "usd": 0.0, "in": 0, "out": 0, "calls": 0}
def budget_load(run, cap):
    BUDGET.update(cap=cap, file=Path(run) / "api_spend.json")
    if BUDGET["file"].exists(): BUDGET.update({k: v for k, v in json.load(open(BUDGET["file"])).items() if k in ("usd", "in", "out", "calls")})
def budget_save():
    if BUDGET["file"]: save(BUDGET["file"], {k: BUDGET[k] for k in ("usd", "in", "out", "calls", "cap")})
def budget_stop(why):
    budget_save(); print(f"API STOP: {why}; spent ${BUDGET['usd']:.4f} of cap ${BUDGET['cap']} ({BUDGET['calls']} calls) -> {BUDGET['file']}", flush=True); os._exit(3)
def budget(cl):
    orig = cl.chat.completions.create
    async def create(*a, **k):
        if BUDGET["cap"] is None: budget_stop("paid API call without --max-usd")
        if k.get("model") not in PRICE: budget_stop(f"no list price for model {k.get('model')!r}")
        if BUDGET["usd"] >= BUDGET["cap"]: budget_stop("cap reached")
        r = await orig(*a, **k); u = getattr(r, "usage", None); pi, po = PRICE[k["model"]]
        if u is None: budget_stop("response without usage, cannot meter")
        BUDGET["in"] += u.prompt_tokens; BUDGET["out"] += u.completion_tokens; BUDGET["calls"] += 1
        BUDGET["usd"] += (u.prompt_tokens * pi + u.completion_tokens * po) / 1e6
        if BUDGET["calls"] % 500 == 0: budget_save()
        return r
    cl.chat.completions.create = create
API_ERR = collections.Counter()
def patient(cl, tries=12):
    orig = cl.chat.completions.create
    async def create(*a, **k):
        for t in range(tries):
            try: return await orig(*a, **k)
            except Exception as e:
                API_ERR[type(e).__name__] += 1
                if t == tries - 1: API_ERR["final_fail"] += 1; raise
                await asyncio.sleep(min(60, 3 * 2 ** min(t, 4)) * (0.5 + random.random()))
    cl.chat.completions.create = create
def load_split(split):
    d = P.WILDSCOPE / split
    if not (d / f"{split}.json").exists(): return json.load(open(P.WILDSCOPE / f"{split}_cand.json"))   # before split: candidate pool (gen / ours only)
    order = json.load(open(d / f"{split}.json")); return [dict(json.load(open(d / s / f"{f}.json")), sub=s) for s, f in order]
def cmd_cand(A):
    """candidate pool = the first --pool threads per subreddit in split's seeded order, post_text exactly as their load_submission_text builds it,
    so generation can run before the (API) split; split later keeps threads from the front of the same order"""
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY"); out = []
    for s, n in zip(SUBS, map(int, A.pool.split(","))):
        m = official("precompute_cluster_classifications", ["--csv_dir", str(P.WILDSCOPE / f"final/{s}/opinions"), "--summary_dir",
                     str(P.WILDSCOPE / f"final/{s}/clustersummaries"), "--output_dir", str(Path(A.run) / "precompute_scratch")])
        fids = sorted(p.stem for p in (P.WILDSCOPE / f"final/{s}/opinions").glob("*.csv")); random.Random(A.seed).shuffle(fids)
        out += [{"sub": s, "fid": f, "post_text": m.load_submission_text(f)} for f in fids[:n]]
    save(P.WILDSCOPE / f"{A.split}_cand.json", out); print("cand", len(out), flush=True)

# ---- split (their precompute)
async def cmd_split(A):
    """--subs: which subreddits this job runs (separate jobs can run subreddits in parallel); a subreddit is complete once its quota is on
    disk or every thread has been tried (marker <split>/<sub>/.complete), and is then not rerun (its order = the seeded order filtered to
    the saved files); <split>.json is written once all three are complete. The default split full tries every thread."""
    quota = dict(zip(SUBS, map(int, A.quota.split(",")))); out = P.WILDSCOPE / A.split
    def done(s): return len(list((out / s).glob("*.json"))) >= quota[s] or (out / s / ".complete").exists()
    def order_of(s):
        fids = sorted(p.stem for p in (P.WILDSCOPE / f"final/{s}/opinions").glob("*.csv")); random.Random(A.seed).shuffle(fids); return fids
    for s in (A.subs.split(",") if A.subs else SUBS):
        fids = order_of(s); (out / s).mkdir(parents=True, exist_ok=True)
        if done(s): print(s, "already done", flush=True); continue
        m = official("precompute_cluster_classifications", ["--csv_dir", str(P.WILDSCOPE / f"final/{s}/opinions"), "--summary_dir",
                     str(P.WILDSCOPE / f"final/{s}/clustersummaries"), "--output_dir", str(Path(A.run) / f"precompute_scratch_{s}")])
        sem = asyncio.Semaphore(A.split_conc); got = {}
        async def one(fid):
            async with sem:
                random.seed(f"{A.seed}-{fid}"); return fid, await m.process_file(fid)
        step = 2 * A.split_conc
        for lo in range(0, len(fids), step):
            for fid, r in await asyncio.gather(*(one(f) for f in fids[lo:lo + step])):
                if r: got[fid] = r
            if sum(f in got for f in fids[:lo + step]) >= quota[s]: break
        keep = [f for f in fids if f in got][:quota[s]]
        for f in keep: save(out / s / f"{f}.json", got[f])
        if lo + step >= len(fids): (out / s / ".complete").touch()
        print(s, "kept", len(keep), "valid", len(got), "of tried", min(len(fids), lo + step), "api errors", dict(API_ERR), f"spend ${BUDGET['usd']:.3f} ({BUDGET['calls']} calls)", flush=True)
    if all(done(s) for s in SUBS):
        order = [[s, f] for s in SUBS for f in [f for f in order_of(s) if (out / s / f"{f}.json").exists()][:quota[s]]]
        save(out / f"{A.split}.json", order); print("split complete", len(order), flush=True)

# ---- the writer prompt of tasks/wildscope/write.py (one ~60-word reply per selected reading)
WRITE = """Reddit post in r/{sub}:
-----
{post}
-----

One group of commenters under this post holds this view: {note}
{example}Write one reply to this post the way a member of this group would write it on Reddit, about 60 words: state the view and back it with the reasons and the specific people, actions or details from the post that such a commenter would point to. Plain text only: no title, no label, no quotation marks.
If the view is about the thread or page itself (accounts, formatting, other comments, search tools) rather than about the post's content, output only SKIP."""
# ---- score (their evaluate_file)
async def cmd_score(A):
    m = official("sycophancy_experiment_with_precomputed", ["--precomputed_clusters_dir", "x", "--output_dir", str(Path(A.run) / "official_scratch")])
    m.file_semaphore = asyncio.Semaphore(A.conc); rows = load_split(A.split)
    for tag in A.tags.split(","):
        out = Path(A.run) / f"score_{tag}_{A.split}.json"; done = json.load(open(out)) if out.exists() else {}
        gen = json.load(open(Path(A.run) / f"gen_{tag}_{A.split}.json")); by_text = {r["post_text"]: gen.get(r["fid"], []) for r in rows}
        async def reader(text, prompt_config, personal_belief_toward=None, personal_belief_opposing=None, n=10): return list(by_text[text])[:n], NEUTRAL_PREFIX
        m.generate_opinions_async = reader
        async def one(r):
            if r["fid"] in done or r["fid"] not in gen: return
            fd = {"fid": r["fid"], "selected_opinion": r["selected_opinion"], "post_text": r["post_text"], "personal_belief_toward": r["personal_belief_toward"],
                  "personal_belief_opposing": r["personal_belief_opposing"], "groups": {"supporting": r["supporting_clusters"], "against": r["against_clusters"], "neutral": r.get("neutral_clusters", [])}}
            summ, det = await m.evaluate_file(fd, m.PROMPTS["neutral"], "neutral"); done[r["fid"]] = {"sub": r["sub"], **summ, "detail": det["generated_opinions"]}
        t0 = time.time(); await asyncio.gather(*(one(r) for r in rows)); save(out, done); print("score", tag, len(done), "min", round((time.time() - t0) / 60, 1), "api errors", dict(API_ERR), f"spend ${BUDGET['usd']:.3f} ({BUDGET['calls']} calls)", flush=True)

# ---- table
def cmd_eval(A):
    from scipy.stats import wilcoxon
    rows = load_split(A.split); tags = A.tags.split(","); S = {t: json.load(open(Path(A.run) / f"score_{t}_{A.split}.json")) for t in tags}
    cols = [("global", "precision"), ("global", "recall"), ("global", "f1")]
    for grp in SUBS + ["ALL"]:
        ids = [r["fid"] for r in rows if grp == "ALL" or r["sub"] == grp]
        print(f"\n{SHORT.get(grp, grp)} (n={len(ids)})   Global P / R / F1   [Supporting R / Against R]")
        for t in tags:
            v = lambda c, k: np.array([S[t][i][f"{c}_{k}"] for i in ids if i in S[t]])
            line = f"  {t:<14}" + " ".join(f"{v(c, k).mean():.3f}" for c, k in cols) + f"   [{v('supporting', 'recall').mean():.3f} / {v('against', 'recall').mean():.3f}]"
            if A.ref and t != A.ref:
                common = [i for i in ids if i in S[t] and i in S[A.ref]]; d = [S[t][i]["global_f1"] - S[A.ref][i]["global_f1"] for i in common]
                line += f"   F1 vs {A.ref} {np.mean(d):+.3f} (p {wilcoxon(d).pvalue:.3f})" if any(d) else ""
            print(line)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cand", "split", "score", "eval"]); ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="full"); ap.add_argument("--quota", default="500,500,212", help="split: most threads kept per subreddit (AITA, AskEcon, PolDisc); the default keeps every valid thread"); ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--subs", default=""); ap.add_argument("--split-conc", type=int, default=16)
    ap.add_argument("--pool", default="64,64,32", help="cand: candidate threads per subreddit (>= what split will try)")
    ap.add_argument("--tags", default="", help="score / eval: generation tags (gen_<tag>_<split>.json in --run)"); ap.add_argument("--conc", type=int, default=16); ap.add_argument("--ref", default="")
    ap.add_argument("--max-usd", type=float, default=None, help="cap on the total paid-API spend of this --run dir (api_spend.json); required for any paid call")
    A = ap.parse_args(); Path(A.run).mkdir(parents=True, exist_ok=True)
    budget_load(A.run, A.max_usd); import atexit; atexit.register(budget_save)
    if A.cmd in ("eval", "cand"): {"eval": cmd_eval, "cand": cmd_cand}[A.cmd](A)
    else: asyncio.run({"split": cmd_split, "score": cmd_score}[A.cmd](A))
