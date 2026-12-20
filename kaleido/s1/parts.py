"""S1 sampler: the base model continues the page (card + Whisper transcript) in independent parts; a part never sees another part's comments.
No plan, angles or examples on the page: fixed like tags (82% natural / 18% high). Every part: regex + one instruction-model pass remove page
residue ("1.5M views", "PM Aug 16", usernames); a line an earlier part kept is dropped. Request seeds are fixed ("gs/p0/<vid>/<part>").
Domain hooks (kaleido/domain.py): page_head, like_tag, keep.
python -m kaleido.s1.parts --state <state dir> --out <dir> --base <url spec> --lm <url spec> --vids a,b [--parts 5] [--per 400] [--group 8]
writes <out>/raw_p<i>.json (before the residue pass), samples_p<i>.json (clean comments of part i: the KPA input), pool.json {v: comments in part order}"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, math, os, random, re
J = lambda p: json.load(open(p))
EXTRA = [r"(AM|PM)\b[\s|,:·\-–]*", r"\|\s*", r"\d+\s*[smhdwy]\b[\s|,:·\-–]+", r"(\d+\s*)?(years?|months?|weeks?|days?|hours?)\s+(ago|later)?\s*[-–|:]\s*", r"\(\s*\d+\s*\w*\s*(ago)?\s*\)\s*", r"comment( text)?\s*:\s*", r"↳\s*"]
def strip2(t):
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(3):
        u = t
        for h in EXTRA: t = re.sub("^" + h, "", t, flags=re.I).strip()
        if t == u: break
    return t
RES = """Lines collected from under a short video ({overall}). Most are comments viewers wrote; some are leftover page text.
For each line give "k": 1 if a viewer could have written it as a comment (any language, emoji only, very short, rude and off-topic all count), 0 if it is page text and not a comment: a count of views, likes, replies or followers, a date or a time or "3 hours ago", a username or handle alone, a "Reply" or "See more" label, a machine-made id, an advertisement, a list of hashtags with no other words.
Lines:
{items}
Return JSON {{"labels": [{{"i": <number>, "k": 0 or 1}}, ...]}} with one entry per line. ONLY the JSON."""
async def filter_lines(by_v, ch, overall):
    """{v: [text]} -> {v: {keep: [...], drop: [...]}}; a line the model did not answer stays"""
    out = {}
    async def batch(v, xs):
        j = await ch.json([{"role": "user", "content": RES.format(overall=overall(v)[:300], items="\n".join(f"{i + 1}. {t[:160]}" for i, t in enumerate(xs)))}], ("labels",), max_tokens=1500, temperature=0); d = set()
        for x in (j or {}).get("labels", []):
            try:
                if int(x.get("k", 1)) == 0: d.add(int(x["i"]) - 1)
            except Exception: pass
        return v, [t for i, t in enumerate(xs) if i not in d], [t for i, t in enumerate(xs) if i in d]
    jobs = []
    for v, cs in by_v.items():
        u = [t for t in dict.fromkeys(strip2(c) for c in cs) if t]; out[v] = {"keep": [], "drop": []}; jobs += [batch(v, u[i:i + 30]) for i in range(0, len(u), 30)]
    for v, k, d in await asyncio.gather(*jobs): out[v]["keep"] += k; out[v]["drop"] += d
    return out
def _like_tag(v, r):
    from kaleido.s1 import page as PG
    return PG.lk(r, r.random() < .82)
def _keep(v, t, tx):
    from kaleido.s1 import page as PG
    return [c for c in (PG.clean(x) for x in tx) if c]
from kaleido import domain as DM
LIKE_TAG, KEEP = DM.hook("like_tag", _like_tag), DM.hook("keep", _keep)   # domain hooks (weibo: a later reposter's profile instead of a like tag; plain reposts counted apart)
async def gen(BASE, head, v, t, need, group):
    _s = int(os.environ.get("KALEIDO_SEED", "0") or 0); rng = random.Random(f"gs/p0/{v}/{t}" + (f"/s{_s}" if _s else "")); out = []
    from kaleido.s1 import page as PG
    for rd in range(4):
        if len(out) >= need: break
        async def one():
            r = random.Random(rng.randrange(2**31)); tag = LIKE_TAG(v, r); tx = await BASE.complete(head + tag, group, 100, ["\n"], r.randrange(2**31)); return KEEP(v, t, tx)
        for x in await asyncio.gather(*(one() for _ in range(math.ceil(1.3 * (need - len(out)) / group)))): out += x
    return out[:need]
async def main(A):
    from kaleido.s1.common import Chat, card_text, transcript, platform
    from kaleido.s1 import page as PG
    VS = A.vids.split(","); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True); ST = {v: J(Path(A.state) / f"{v}.json")["card"] for v in VS}; overall = lambda v: ST[v].get("overall", "")
    BASE = PG.Base(A.base, concurrency=int(os.environ.get("KALEIDO_BASE_CONC", 384))); ch = Chat(A.lm, concurrency=220)
    head = lambda v: f"A {platform(v)} video and comments from its comment section. Each comment shows how many likes it got.\n\n" + card_text(v, ST[v]) + "\n\nTranscript (Whisper, may contain errors):\n" + transcript(v) + "\nComments:\n"
    HEAD = {v: DM.hook("page_head", head)(v) for v in VS}
    leaves = {v: [] for v in VS}
    for t in range(1, A.parts + 1):
        f = OUT / f"samples_p{t}.json"; fr = OUT / f"raw_p{t}.json"
        if f.exists(): new = J(f)
        else:
            if fr.exists(): raw = J(fr)
            else: raw = dict(zip(VS, await asyncio.gather(*(gen(BASE, HEAD[v], v, t, A.per, A.group) for v in VS)))); json.dump(raw, open(fr, "w"), ensure_ascii=False)
            C = await filter_lines(raw, ch, overall); seen = {v: set(leaves[v]) for v in VS}; new = {v: [c for c in C[v]["keep"] if c not in seen[v]] for v in VS}; json.dump(new, open(f, "w"), ensure_ascii=False)
            keep = sum(len(x["keep"]) for x in C.values()); drop = sum(len(x["drop"]) for x in C.values()); print(f"part {t}: kept {keep} dropped {drop} ({drop / max(1, keep + drop):.3f}), new {sum(map(len, new.values()))}", flush=True)
        for v in VS: leaves[v] = leaves[v] + new[v]
    json.dump(leaves, open(OUT / "pool.json", "w"), ensure_ascii=False); print("PARTS_DONE", flush=True)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--out", required=True); ap.add_argument("--base", required=True); ap.add_argument("--lm", required=True); ap.add_argument("--vids", required=True)
    ap.add_argument("--parts", type=int, default=5); ap.add_argument("--per", type=int, default=400); ap.add_argument("--group", type=int, default=8); asyncio.run(main(ap.parse_args()))
