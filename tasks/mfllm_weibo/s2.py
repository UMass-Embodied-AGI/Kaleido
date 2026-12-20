"""MF-LLM Weibo S2 on the Chinese S1 of tasks/mfllm_weibo/run.sh (scripts/s1.sh in the weibo domain).
Protocol (MF-LLM's run_mf_batch.py): per event the first 300 reposts by time, steps of 16 agents; agents 1-48 (steps 1-3) copy the real
reposts, agents 49.. are simulated, each in the place of one real user. Output = <out>/gen/<event>.csv in run_mf_batch's format (same agents,
real_comment, step, state), so their evaluate_gpt_batch.py (gpt-4o-mini labels) and metrics.py score it unchanged. Inputs are the ones the
baselines get: the post, the 48 seen reposts, and per agent the fields of their build_state.
  s1from: groups = the k200 readings of the event (note, count) + the group "只转发，不写内容" (plain repost) with count C * q / (1 - q),
          C = the readings' total, q = plain share of the S1 base samples (plain_counts.json); pi_0 = Dirichlet prior N0 * pi_S1 updated with the
          48 seen reposts matched to the groups (+.5 each); N0 = 16 for Gemma-4-12B, fitted on 10 train events.
  s2:     the seen reposts are in the section (0 likes, never output); before step 4 the groups read them -> post intent; each step the agents
          draw a group ~ pi * (post + eps), the base model writes --bo candidates on the repost page with the group note as the angle line and
          the agent's profile, the instruction model picks the best (the plain group posts "转发微博" without a call); then the groups read the
          visible list (top 20 by likes + 20 newest) -> like / post / move; pi moves (--delta), newcomers of the next step enter with pi_0; the
          instruction model writes a memory note after every step.
python tasks/mfllm_weibo/s2.py s1from --s1-run <run> --out <run>/s2 --lm <url spec> --it-model <name> --base <url spec> --base-model <name> --n0 N ...
python tasks/mfllm_weibo/s2.py s2 <the same arguments> --bo 8 --delta .15   (tasks/mfllm_weibo/run.sh)"""
import sys, os; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, csv, datetime, json, random, re

import numpy as np
from kaleido.llm import LM
from kaleido.s1 import page as PG
from kaleido import paths as P
ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["s1from", "s2"]); ap.add_argument("--s1-run", default="", help="s1from: the S1 run dir"); ap.add_argument("--out", required=True); ap.add_argument("--lm", required=True)
ap.add_argument("--it-model", required=True); ap.add_argument("--base", required=True); ap.add_argument("--base-model", required=True); ap.add_argument("--events", default="")
ap.add_argument("--bo", type=int, default=8); ap.add_argument("--delta", type=float, default=.15); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n0", type=float, default=48.0, help="prior weight of the S1 shares in pi_0 (pseudo-count); run.sh uses 16 (Gemma-4-12B)")
ap.add_argument("--match-batch", type=int, default=40, help="reposts per matching call")
ap.add_argument("--no-memory", action="store_true", help="no memory note after the steps")
A = ap.parse_args(); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get("KALEIDO_MF_DATA") or P.MF_WEIBO) / "events"   # the test events as events/<mid>.json
# the 20 events run_mf_batch.py marks "Existing" (its DEFAULT_EVENTS), with their file ids and classes
EVENTS = {"sewage": ("3533780360431082", "News"), "weibo": ("3472189711824480", "News"), "traffic": ("3455278454240838", "News"), "fund": ("3437038370353137", "News"),
          "bank": ("13347733575", "News"), "towing": ("3910494551004498", "News"), "liuxiang": ("3476720403686044", "Sports"), "hengda": ("3911688812086927", "Sports"),
          "football": ("3917810986061517", "Sports"), "retirement": ("3454256721550776", "Politics"), "property": ("3479678805595388", "Politics"), "wage": ("3918809943738630", "Politics"),
          "phone": ("3476379494883694", "Technology"), "water": ("3466379833885944", "Health"), "durian": ("3607987484215361", "Health"), "attack": ("3909189702979876", "Crime"),
          "kangxi": ("3464863219571406", "Culture"), "conspiracy": ("3463394076393322", "Culture"), "lobster": ("3466544342618479", "Culture"), "houge": ("3555198087457574", "Culture")}
NMAX, STEP, SEEN, SIM_START = 300, 16, 48, 50
sys.path.insert(0, str(P.MF_LLM))
from mf_llm.mean_field_utils.update_prompt import build_state   # their state text, for the csv only
def load(name):
    """run_mf_batch.run_simulation's agents: reposts by time, first NMAX, empty text -> "转发微博" + original_text (name = a test event, or a train mid)"""
    mid, cls = EVENTS.get(name, (name, "train")); f = (DATA if name in EVENTS else DATA.parent / "train") / f"{mid}.json"; d = json.load(open(f)); tw = sorted(d[1:], key=lambda x: x.get("t", 0))[:NMAX]
    ag = [{"uid": x["uid"], "text": x["text"] if x["text"] else "转发微博" + x["original_text"], "user_description": x.get("user_description", "未知"),
           "friends_count": x.get("friends_count", 0), "followers_count": x.get("followers_count", 0),
           "hot_count": x.get("reposts_count", 0) + x.get("attitudes_count", 0) + x.get("comments_count", 0)} for x in tw]
    return {"name": name, "file": str(f), "cls": cls, "topic": d[0]["text"], "date": datetime.datetime.fromtimestamp(int(d[0]["t"])).strftime("%Y-%m-%d"), "agents": ag}
def prof(a):
    """the profile fields of their build_state (description, friends / followers level) as a short page prefix"""
    fo = a["followers_count"] or 0; fr = a["friends_count"] or 0
    il = "非常小" if fo < 100 else "较小" if fo <= 500 else "适中" if fo <= 1000 else "较大" if fo <= 10000 else "非常大"
    fl = "非常少" if fr < 10 else "较少" if fr <= 30 else "适中" if fr <= 1000 else "较多" if fr <= 3000 else "非常多"
    desc = re.sub(r"\s+", " ", str(a["user_description"] or "")).strip()[:30] or "无"
    return f"简介：{desc}｜关注{fl}｜影响力{il}"
HEAD = ("新浪微博。一条微博和它下面的转发，按时间先后排列。每条转发前的方括号里是转发者的资料；“转发微博”表示只转发、没写内容，"
        "“//@某人:”后面是被转发的上一层内容。\n\n原微博（{date}）：{topic}\n\n转发：\n")
def page(ev): return HEAD.format(date=ev["date"], topic=ev["topic"]) + "".join(f"[{prof(a)}] {a['text'][:140]}\n" for a in ev["agents"][:SEEN])
ANG = "（下面的转发来自这样的网友：{a}）\n"
def clean(t):
    t = re.sub(r"\s+", " ", t or "").strip()
    if t.startswith("[简介") and "]" in t: t = t[t.index("]") + 1:].strip()   # a profile prefix (not a leading [哈哈] emoticon)
    return t[:140] or "转发微博"   # an empty repost is "转发微博" (Weibo's default text; evaluate_gpt_batch fills NaN the same way)
MT_SYS = "你把转发归到它表达的要点上。转发表达了某个要点（换个说法、更具体的说法都算）就归到那个要点；都不符合就填 0。"
MT_USER = """要点：
{P}

转发：
{cs}

只返回一行紧凑 JSON：{{"m": {{"<转发编号>": <要点编号或 0>, ...}}}}，每个转发编号都要有。"""
PICK_U = """原微博：{topic}

一位网友想发一条这样的转发：“{note}”
为它写的候选转发：
{cands}

把明确符合这一点的候选都列进 ok。再挑出最好的一条：符合这一点、针对的是这条微博，而且读起来像真实的微博转发。只返回 JSON：{{"ok": [候选编号], "best": <候选编号>}}"""
GROUP_SYS = "你模拟一群群正在浏览一条微博转发区的网友。按每一群网友会怎么做来回答。"
GROUP_U = """原微博（{date}）：{topic}

到目前为止转发区的情况（模拟记录）：
{memory}

现在：{tl}。转发区目前能看到的转发（编号 | 赞 | 内容）：
{visible}

正在看这条微博的几群网友（编号：他们怎么想、想说什么）：
{groups}

对每一群网友，在他们浏览上面这些转发时：
- like：他们大多数人会点赞的转发编号（0–3 个，没有合适的就 []）
- post：看完之后还有多少人想自己转发并写点什么：0 没有（已经有人说了，点个赞就行），1 少数，2 一些，3 很多
- move：能把这群人里一部分人拉到它那边观点的一条转发的编号，没有就 null
只返回 JSON：{{"g<编号>": {{"like": [...], "post": <0-3>, "move": <编号或 null>}}, ...}}，每一群都要有。"""
MEM_U = """[模拟进行中：已有 {n} 条转发] 当前状态：
点赞最多的转发（赞 | 群体观点 | 内容）：
{top}
占比上升的群体：{up}
占比下降的群体：{down}
接下来最想转发的群体：{post}
写一条记录（不超过 60 字）：转发区在怎么发展，什么占主导，什么在上升，哪些观点在拉人。只返回 JSON：{{"note": "..."}}"""
LMC = LM(A.lm, model=A.it_model, cache=OUT / f"cache_lm_{A.phase}.jsonl"); BASE = PG.Base(A.base, model=A.base_model)
def ints(x):
    try: return int(str(x).strip().lstrip("cCgG"))
    except Exception: return None
async def match(P, cs):
    Pt = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(P)); asg = [0] * len(cs)
    async def batch(lo):
        part = cs[lo:lo + A.match_batch]; m = (await LMC.json([{"role": "system", "content": MT_SYS}, {"role": "user", "content": MT_USER.format(P=Pt, cs="\n".join(f"{i + 1}. {c[:120]}" for i, c in enumerate(part)))}],
                                                   1500, check=lambda j: isinstance(j.get("m"), dict)) or {}).get("m", {})
        for kk, vv in m.items():
            i, p = ints(kk), ints(vv)
            if i is not None and p is not None and 1 <= i <= len(part) and 1 <= p <= len(P): asg[lo + i - 1] = p
    await asyncio.gather(*(batch(lo) for lo in range(0, len(cs), A.match_batch))); return asg
def fmt(x): return str(int(round(x)))
async def group_step(ev, memory, tl, vis, roots):
    vl = "\n".join(f'c{c["k"]} | {fmt(c["likes"])} | {c["text"][:120]}' for c in vis) or "（还没有转发）"; kset = {c["k"] for c in vis}; out = {}; ids = list(range(len(roots)))
    async def call(part):
        gl = "\n".join(f"g{j}: {roots[j]['note']}" for j in part)
        r = await LMC.json([{"role": "system", "content": GROUP_SYS}, {"role": "user", "content": GROUP_U.format(date=ev["date"], topic=ev["topic"], memory=memory, tl=tl, visible=vl, groups=gl)}],
                           2500, temperature=.5, check=lambda j: isinstance(j, dict) and any(f"g{q}" in j for q in part), tag=tl) or {}
        for q in part:
            x = r.get(f"g{q}") if isinstance(r.get(f"g{q}"), dict) else {}
            like = [k for k in (ints(s) for s in (x.get("like") or [])[:3]) if k in kset] if isinstance(x.get("like"), list) else []
            post = ints(x.get("post")); mv = ints(x.get("move")) if x.get("move") not in (None, "null", "") else None
            out[q] = {"like": like, "post": min(3, max(0, post if post is not None else 1)), "move": mv if mv in kset else None, "ok": bool(x)}
    await asyncio.gather(*(call(ids[i:i + 25]) for i in range(0, len(ids), 25))); return out
async def pick(ev, note, cands, sd):
    if len(cands) <= 1: return (cands[0] if cands else "转发微博"), -1
    r = await LMC.json([{"role": "user", "content": PICK_U.format(topic=ev["topic"], note=note, cands="\n".join(f'{i + 1}. “{c}”' for i, c in enumerate(cands)))}], 200,
                       check=lambda j: "best" in j, tag=str(sd)) or {}
    k = (ints(r.get("best")) or 1) - 1; k = k if 0 <= k < len(cands) else 0; return cands[k], k
def prior0(S1, n0):
    """pi_0 = (n0 * pi_sim + seen counts + .5) normalised; pi_sim = round-0 sample counts share"""
    c = np.array([r["count"] for r in S1["roots"]], float); ps = c / c.sum() if c.sum() else np.full(len(c), 1 / len(c))
    seen = np.bincount([a for a in S1["seen_root"] if a >= 0], minlength=len(c))[:len(c)].astype(float)
    p = n0 * ps + seen + .5; return p / p.sum()
async def s2(ev, S1):
    roots = S1["roots"]; n = len(roots); ag = ev["agents"]; pg = page(ev); rng = random.Random(f"s2/{A.seed}/{ev['name']}")
    pi0 = prior0(S1, A.n0); pi = pi0.copy()
    env = [{"k": i, "root": S1["seen_root"][i], "text": a["text"][:140], "likes": 0.0, "warm": True} for i, a in enumerate(ag[:SEEN])]
    steps = list(range(SEEN // STEP, (len(ag) + STEP - 1) // STEP)); m = 1.0 / max(1, len(steps)); cum = 0.0; notes = []; trace = []; gen = {}
    conv = [{"role": "user", "content": f"原微博（{ev['date']}）：{ev['topic']}\n\n最早的 {SEEN} 条真实转发：\n" + "\n".join(f"- {a['text'][:80]}" for a in ag[:SEEN])},
            {"role": "assistant", "content": json.dumps({"note": "这是最早的转发。"}, ensure_ascii=False)}]
    def visible(): top = sorted(env, key=lambda c: (-c["likes"], c["k"]))[:20]; ids = {c["k"] for c in top}; return top + [c for c in sorted(env, key=lambda c: -c["k"]) if c["k"] not in ids][:20]
    G0 = await group_step(ev, "（刚开始）", f"已有最早的 {SEEN} 条转发", visible(), roots); post = np.array([G0[j]["post"] for j in range(n)], float)
    for s in steps:
        idx = list(range(s * STEP, min((s + 1) * STEP, len(ag)))); js = [rng.choices(range(n), weights=pi * (post + .1))[0] for _ in idx]
        async def write(i, j, sd):
            if roots[j].get("src") == "plain": return "转发微博", {"cands": [], "pick": -1}   # MF2: the plain-repost group
            r = random.Random(sd); cands = list(dict.fromkeys(clean(t) for t in await BASE.complete(pg + ANG.format(a=roots[j]["note"]) + f"[{prof(ag[i])}] ", A.bo, 80, ["\n"], r.randrange(2**31))))
            t, k = await pick(ev, roots[j]["note"], cands, sd); return t, {"cands": cands, "pick": k}
        res = await asyncio.gather(*(write(i, j, rng.randrange(2**31)) for i, j in zip(idx, js)))
        for i, j, (t, inf) in zip(idx, js, res): gen[i] = t; env.append({"k": len(env), "root": j, "text": t, "likes": 0.0, "agent": i, **inf})
        vis = visible(); memory = "\n".join(f"- {x}" for x in notes if x) or "（刚开始）"
        G = await group_step(ev, memory, f"已有 {len(env)} 条转发", vis, roots); byk = {c["k"]: c for c in env}; cum += m
        for j, g in G.items():
            for k in g["like"]: byk[k]["likes"] += 100 * m * pi[j]
        old = pi.copy(); new = pi.copy()
        for j, g in G.items():
            if g["move"] is not None and byk[g["move"]]["root"] not in (None, -1, j): d = A.delta * old[j]; new[j] -= d; new[byk[g["move"]]["root"]] += d
        post = np.array([G[j]["post"] for j in range(n)], float); nxt = m if s != steps[-1] else 0.0
        pi = (cum * new + nxt * pi0) / (cum + nxt); pi /= pi.sum()
        top = sorted([c for c in env if not c.get("warm")], key=lambda c: -c["likes"])[:8]; dl = pi - old
        u = MEM_U.format(n=len(env), top="\n".join(f'{fmt(c["likes"])} | {roots[c["root"]]["note"]} | {c["text"][:100]}' for c in top),
                         up="；".join(roots[j]["note"] for j in np.argsort(-dl)[:4]), down="；".join(roots[j]["note"] for j in np.argsort(dl)[:4]), post="；".join(roots[j]["note"] for j in np.argsort(-(pi * post))[:4]))
        r = {} if A.no_memory else (await LMC.json(conv + [{"role": "user", "content": u}], 300, temperature=.5, check=lambda j: "note" in j, tag=f"mem{s}") or {})
        note = str(r.get("note", "")).strip(); notes.append(note); conv += [{"role": "user", "content": u}, {"role": "assistant", "content": json.dumps({"note": note}, ensure_ascii=False)}]
        trace.append({"step": s + 1, "groups": js, "pi_top": [[int(j), float(pi[j])] for j in np.argsort(-pi)[:10]], "moves": sum(g["move"] is not None for g in G.values()),
                      "post_mean": float(post.mean()), "ok": float(np.mean([g["ok"] for g in G.values()])), "note": note})
    json.dump({"pi0": pi0.tolist(), "pi_final": pi.tolist(), "env": env, "trace": trace}, open(OUT / "s2" / f"{ev['name']}.json", "w"), ensure_ascii=False, indent=0)
    return gen
PLAIN = re.compile(r"^(转发微博|转发|轉發微博|轉發|repost)?[\s。.!！~～]*$", re.I)
ZH_U = """下面是对一条微博的转发的编号要点（英文）。把每条翻译成简短的中文（4–20 字），意思不变，不要加内容。只返回 JSON：{{"zh": ["...", ...]}}，条数和顺序与原文相同。
{items}"""
async def s1from(ev):
    """MF2: S2 input from the final S1 (see the module doc) -> <out>/s1/<event>.json in s1()'s format"""
    f = OUT / "s1" / f"{ev['name']}.json"
    if f.exists(): return json.load(open(f))
    R = Path(A.s1_run); rs = json.load(open(R / "k200" / f"{ev['name']}.json"))["roots"]; pc = json.load(open(R / "plain_counts.json")).get(ev["name"], {})
    pl, al = (sum(c[0] for c in pc.values()), sum(c[1] for c in pc.values())) if pc else (0, 0); q = min(.95, pl / max(1, al))
    en = [r["note"] for r in rs]; zh = []
    if all(re.search(r"[\u4e00-\u9fff]", x) for x in en): zh = list(en)   # MF2: a Chinese S1 (mf_s1c.py) needs no translation
    for lo in (range(0, len(en), 40) if not zh else []):
        part = en[lo:lo + 40]; j = await LMC.json([{"role": "user", "content": ZH_U.format(items="\n".join(f"{i + 1}. {x}" for i, x in enumerate(part)))}], 3000,
                                                   check=lambda j: isinstance(j.get("zh"), list) and len(j["zh"]) == len(part)) or {}
        z = j.get("zh") if isinstance(j.get("zh"), list) and len(j["zh"]) == len(part) else part; zh += [str(x).strip() or e for x, e in zip(z, part)]
    roots = [{"note": z, "note_en": e, "count": int(r["count"]), "src": "k200"} for z, e, r in zip(zh, en, rs)]; C = sum(r["count"] for r in roots)
    roots.append({"note": "只转发，不写内容", "note_en": "plain repost", "count": int(round(C * q / (1 - q))), "src": "plain"})
    for i, r in enumerate(roots): r["id"] = i
    seen = [a["text"][:120] for a in ev["agents"][:SEEN]]; isp = [bool(PLAIN.match(t)) or t.startswith("转发微博") for t in seen]
    asg = await match([r["note"] for r in roots[:-1]], [t for t, p in zip(seen, isp) if not p]); it = iter(asg)
    seen_root = [len(roots) - 1 if p else next(it) - 1 for p in isp]
    out = {"roots": roots, "seen_root": seen_root, "q_sim": q, "n_readings": len(rs), "from": str(R)}
    f.parent.mkdir(exist_ok=True); json.dump(out, open(f, "w"), ensure_ascii=False, indent=0)
    print(ev["name"], "roots", len(roots), "q_sim", round(q, 3), "seen plain", sum(isp), "seen matched", sum(a > 0 for a in asg), "/", len(asg), flush=True); return out
COLS = ["step", "agent_index", "topic", "state", "generated_comment", "real_comment", "log_prob", "mf_loss", "mean_field", "hot_count", "file", "event", "file_class"]
def write_csv(ev, gen):
    """run_mf_batch's gen/<event>.csv: every agent, generated = real for the copied ones, log_prob 10 (= no NLL, as their API rows)"""
    f = OUT / "gen" / f"{ev['name']}.csv"; f.parent.mkdir(exist_ok=True); tmp = f.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(COLS)
        for i, a in enumerate(ev["agents"]):
            w.writerow([i // STEP + 1, i + 1, ev["topic"], build_state(a), gen.get(i, a["text"]), a["text"], 10, 0.0, "", a["hot_count"], ev["file"], ev["name"], ev["cls"]])
    tmp.rename(f)
async def main():
    names = A.events.split(",") if A.events else list(EVENTS); evs = [load(k) for k in names]
    args = {"alg": "kaleido", "model": f"{A.base_model} + {A.it_model}", "events": ",".join(names), "batch_size": STEP, "simulation_start": SIM_START, "comment_n": NMAX, "seed": A.seed,
            "bo": A.bo, "delta": A.delta, "n0": A.n0, "no_memory": A.no_memory,
            **({"match_batch": A.match_batch} if A.match_batch != 40 else {})}
    af = OUT / "args.json"
    if af.exists() and json.load(open(af)) != args: sys.exit(f"{af} holds other arguments; use a new --out")
    af.write_text(json.dumps(args, indent=2, ensure_ascii=False))
    todo = [e for e in evs if len(e["agents"]) > SEEN]
    if A.phase == "s1from":
        await asyncio.gather(*(s1from(e) for e in todo)); print("s1from done", dict(LMC.st), flush=True); return
    (OUT / "s2").mkdir(exist_ok=True); sem = asyncio.Semaphore(20)
    async def one(e):
        if (OUT / "gen" / f"{e['name']}.csv").exists(): return
        async with sem:
            gen = await s2(e, json.load(open(OUT / "s1" / f"{e['name']}.json"))) if e in todo else {}
        write_csv(e, gen); print("s2", e["name"], "simulated", len(gen), flush=True)
    await asyncio.gather(*(one(e) for e in evs)); print("s2 done", dict(LMC.st), dict(BASE.st), flush=True)
asyncio.run(main())
