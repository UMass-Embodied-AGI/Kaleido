"""S1 key point analysis (KPA) of each sampled part: up to --k points ("what a group of commenters does about which specific point"), every
comment matched to a point (batches of KALEIDO_MATCH_BATCH, default 40) -> counts; --kpa-rounds > 1 adds residual passes, each extracting up to
--kpa-k2 new points from the comments that matched no point so far, until fewer than --kpa-min-res unmatched comments remain or a pass adds none.
Instruction model, thinking off, temperature 0 (0.4 on retries). Prompts: kaleido/s1/kpa_prompts.py, or the domain's KPA_PROMPTS (weibo: Chinese).
Each finished video is checkpointed (<out>/kpa_<mode>.ckpt.jsonl), so a restart only redoes the rest.
python -m kaleido.s1.kpa --lm <url spec> --out <samples dir> --modes p1,p2,... --vids a,b [--k 50 --kpa-rounds 4 --kpa-k2 30]
reads <out>/samples_<mode>.json {v: [comment]}, writes <out>/kpa_<mode>.json {v: {points, counts}} (points by count, descending)"""
import argparse, asyncio, importlib, json, os
from collections import Counter
from pathlib import Path
from openai import AsyncOpenAI
from kaleido import config as CF, domain as DM
from kaleido.common import safe_json, salvage, nosur
from kaleido.s1.common import urls, platform
KP = importlib.import_module(getattr(DM.D, "KPA_PROMPTS", "kaleido.s1.kpa_prompts"))
MATCH = int(os.environ.get("KALEIDO_MATCH_BATCH", "40")); PER_URL = int(os.environ.get("KALEIDO_KPA_PER_URL", "48"))
STATS = Counter(); INF = Counter(); CL = {}; RR = [0]
def client():
    us = urls(A.lm); RR[0] += 1; u = min(us, key=lambda x: (INF[x], (us.index(x) - RR[0]) % len(us)))
    if u not in CL: CL[u] = AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=14400, max_retries=0)
    return CL[u], u
async def lm_json(s, u, mt=4000):
    for a in range(4):
        try:
            async with SEM:
                cl, url = client(); INF[url] += 1
                try: r = await cl.chat.completions.create(model=CF.LM_MODEL, messages=[{"role": "system", "content": s}, {"role": "user", "content": u}],
                    temperature=0.0 if a == 0 else 0.4, max_tokens=mt, response_format={"type": "json_object"}, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                finally: INF[url] -= 1
            d = nosur(safe_json(nosur(r.choices[0].message.content or "")))
            if d: return d
            if r.choices[0].finish_reason == "length":   # truncated: keep what was fully written
                d = nosur(salvage(nosur(r.choices[0].message.content or ""), ("points", "m")))
                if d: STATS["salvaged"] += 1; return d
        except Exception as e: print("LMERR", str(e)[:80], flush=True); STATS["err"] += 1
    return {}
def points(d, k):
    """the extracted points; a point written as an object ({"point": ...}, as Qwen2-7B does in Chinese) gives its text"""
    out = []
    for p in d.get("points", []):
        if isinstance(p, dict): p = p.get("point") or next((x for x in p.values() if isinstance(x, str)), "")
        if isinstance(p, str) and p.strip(): out.append(p.strip())
    return out[:k]
async def kpa_round(sys_, uniq, k):
    """one pass: up to k points over the comments, then every comment matched; returns points, assignment per comment (0 = none)"""
    d = await lm_json(sys_, KP.KP_USER.format(cs="\n".join(f"{i+1}. {c[:200]}" for i, c in enumerate(uniq)), k=k), 5000 if k <= 50 else 9000)
    P = points(d, k)
    if not P: return [], [0] * len(uniq)
    Pt = "\n".join(f"{i+1}. {p}" for i, p in enumerate(P)); asg = [0] * len(uniq)
    async def batch(lo):
        part = uniq[lo:lo + MATCH]; m = (await lm_json(KP.MT_SYS, KP.MT_USER.format(P=Pt, cs="\n".join(f"{i+1}. {c[:200]}" for i, c in enumerate(part))), 1500)).get("m", {})
        for kk, vv in m.items():
            try:
                i, p = int(kk) - 1, int(vv)
                if 0 <= i < len(part) and 1 <= p <= len(P): asg[lo + i] = p
            except Exception: pass
    await asyncio.gather(*(batch(lo) for lo in range(0, len(uniq), MATCH)))
    return P, asg
async def kpa(v, cs):
    sys_ = KP.KP_SYS.replace("{platform}", platform(v)); uniq = list(dict.fromkeys(c.strip() for c in cs if c.strip())); P, cnt = [], Counter(); rest = uniq
    for rd in range(A.kpa_rounds):
        Pn, asg = await kpa_round(sys_, rest, A.k if rd == 0 else A.kpa_k2)
        if not Pn: break
        off = len(P); P += Pn; cnt.update(off + a for a in asg if a); rest = [c for c, a in zip(rest, asg) if not a]; STATS[rd] += len(Pn)
        if len(rest) < A.kpa_min_res: break
    order = sorted(range(1, len(P) + 1), key=lambda p: -cnt[p]); return [P[p - 1] for p in order], [cnt[p] for p in order]
async def main():
    global SEM
    SEM = asyncio.Semaphore(PER_URL * max(1, len(urls(A.lm))) if not A.lm.startswith("@") else PER_URL * 6)
    vids = A.vids.split(","); out = Path(A.out)
    for mode in A.modes.split(","):
        f = out / f"kpa_{mode}.json"
        if f.exists(): continue
        S = json.load(open(out / f"samples_{mode}.json")); ck = out / f"kpa_{mode}.ckpt.jsonl"; done = {}
        if ck.exists():
            for l in open(ck):
                try: d = json.loads(l); done[d["v"]] = (d["points"], d["counts"])
                except Exception: pass
        lim = asyncio.Semaphore(int(os.environ.get("KALEIDO_KPA_VIDS", "60")))
        async def one(v):
            if v in done: return done[v]
            async with lim: r = await kpa(v, S.get(v, []))
            if r[0]:
                with open(ck, "a") as fh: fh.write(json.dumps({"v": v, "points": r[0], "counts": r[1]}, ensure_ascii=False) + "\n")
            return r
        print("kpa", mode, "resumed", len(done), "of", len(vids), flush=True); res = await asyncio.gather(*(one(v) for v in vids))
        f.write_text(json.dumps({v: {"points": p, "counts": c} for v, (p, c) in zip(vids, res)}, ensure_ascii=False, indent=1))
        print("kpa", mode, "points/video", round(sum(len(p) for p, _ in res) / len(res), 2), "videos without points", sum(not p for p, _ in res), "per round", dict(STATS), flush=True); STATS.clear()
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--lm", required=True); ap.add_argument("--out", required=True); ap.add_argument("--modes", required=True); ap.add_argument("--vids", required=True)
    ap.add_argument("--k", type=int, default=50); ap.add_argument("--kpa-rounds", type=int, default=4); ap.add_argument("--kpa-k2", type=int, default=30); ap.add_argument("--kpa-min-res", type=int, default=40)
    A = ap.parse_args(); asyncio.run(main())
