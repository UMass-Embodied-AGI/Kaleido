"""The comment-section page the base model continues in the S2 writer (kaleido/s2/world.py): the group's exemplar videos with their real
comments and like counts, then the target video as its card, an optional angle line, "Comments:" and a like tag; plus the cleaning of what the
base model writes around a comment (clean, keep) and the client for the base servers (Base)."""
import asyncio, math, os, re
from collections import Counter
from openai import AsyncOpenAI
from kaleido.s1.common import card_text, urls, platform
LB = (["1k+", "100-999"], [0.5, 0.5]); LALL = (["0", "1-9", "10-99", "100-999", "1k+"], [.29, .55, .12, .03, .02]); CLEAN = Counter(); COPIES = Counter()
def fmt_likes(n): return f"{n / 1000:.1f}k".replace(".0k", "k") if n >= 1000 else str(n)
def bucket_likes(b, r):
    lo, hi = {"0": (0, 0), "1-9": (1, 9), "10-99": (10, 99), "100-999": (100, 999), "1k+": (1000, 30000)}[b]
    return fmt_likes(int(round(math.exp(r.uniform(math.log(lo), math.log(hi)))))) if lo else "0"
def lk(r, natural): return f"[{bucket_likes(r.choices(*(LALL if natural else LB))[0], r)} likes] "
def shot_block(sp, u, k, r):
    x = sp["shots"][u]; rows = r.sample(x["comments"], min(k, len(x["comments"]))); rows.sort(key=lambda c: -c[1])
    return f"Caption: {x['caption']}\nComments:\n" + "".join(f"[{fmt_likes(n)} likes] {t[:200]}\n" for t, n in rows), [t for t, _ in rows]
def page(sp, v, card, context, angle, r, bg=True, nv=3, nc=8):
    """(page text up to "Comments:\\n", the shot comments): context related = nv retrieved videos x nc comments (default 3 x 8), one_community = 1 x 20, else none"""
    shots, ex = [], []; pool = [u for u, _ in sp["pools"][v]["ret"]]
    if context == "related":
        for u in r.sample(pool, min(nv, len(pool))): b, e = shot_block(sp, u, nc, r); shots.append(b); ex += e
    elif context == "one_community" and pool: b, e = shot_block(sp, r.choice(pool), 20, r); shots, ex = [b], e
    head = (f"{platform(v)} videos and comments from their comment sections. Each comment shows how many likes it got.\n\n" if shots else
            f"A {platform(v)} video and comments from its comment section. Each comment shows how many likes it got.\n\n")
    body = "".join(f"Video {i + 1}\n{b}\n" for i, b in enumerate(shots))
    return head + body + (f"Video {len(shots) + 1}\n" if shots else "") + card_text(v, card, bg=bg) + (f"\n(The comments below react to: {angle})" if angle else "") + "\nComments:\n", ex
HEADS = [r"<(strong|b)>[^<]{0,40}</\1>\s*[:\-–]?", r"[↪➡️🗨️💬🔸]+\s*", r"\d{1,2}:\d{2}(:\d{2})?(\.\d+)?\s*", r"\d{4}-\d{2}-\d{2}[ T]?(\d{2}:\d{2}(:\d{2})?(\.\d+)?)?\s*",
         r"\d{1,2}/\d{1,2}/\d{2,4}[;,]?\s*", r"\d+\s*(s|m|h|d|w|mo|y|seconds?|minutes?|hours?|days?|weeks?|months?)\s+ago\b\s*", r"\d{1,3}[.)]\s+", r"#?\d{1,3}\s*[-:]\s+",
         r"@?[\w.\-]{2,30}\s*:\s+", r"(Comment|Response|Commenter|Reply)\s*:\s*", r"\[[^\]]*likes\]\s*", r"[:\-–]\s+"]
META = re.compile(r"^(\[?\d+\s*(replies|reply|likes?|comments?|more)?\]?:?|comments?:?|\d+\s*(s|m|h|d|w)|(\d+\s*)?\w*\s*ago|[^\w\U0001F300-\U0001FAFF☀-➿]{0,3})$", re.I)
def clean(t):
    t0 = t = re.sub(r"\s+", " ", t).strip()
    for _ in range(4):
        u = t
        for h in HEADS: t = re.sub("^" + h, "", t, flags=re.I).strip()
        if t == u: break
    t = re.sub(r"<[^>]{1,40}>", "", t).strip()
    if not t or META.match(t) or not re.search(r"[^\W\d_]|[\U0001F300-\U0001FAFF☀-➿]", t): CLEAN["dropped"] += 1; return ""
    if t != t0: CLEAN["cleaned"] += 1
    return t
def keep(t, ex):
    t = clean(t)
    if t and ex and t.lower() in {e.lower() for e in ex}: COPIES["copied"] += 1; return ""
    return t
class Base:
    """Gemma-4-12B base completions over the servers in a url spec (@file re-read every 30 s); each request goes to the least loaded server"""
    def __init__(self, spec, model=None, concurrency=192):
        from kaleido import config as CF
        model = model or CF.BASE_MODEL
        self.spec, self.model, self.sem, self.cl, self.inf, self.rr, self.st = spec, model, asyncio.Semaphore(concurrency), {}, Counter(), 0, Counter()
    async def complete(self, prompt, n, max_tokens, stop, seed):
        for a in range(120):   # server errors: retried ~10 min; an empty url list (servers not up yet) is waited out
            while not urls(self.spec): await asyncio.sleep(30)
            try:
                async with self.sem:   # pick the server once a slot is free (picking before the wait queued requests on the slow servers)
                    us = urls(self.spec); self.rr += 1; u = min(us, key=lambda x: (self.inf[x], (us.index(x) - self.rr) % len(us)))
                    if u not in self.cl: self.cl[u] = AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=900, max_retries=0)
                    self.inf[u] += 1
                    try: r = await self.cl[u].completions.create(model=self.model, prompt=prompt, n=n, temperature=1.0, top_p=0.95, max_tokens=max_tokens, stop=stop, seed=(seed + 7919 * a) % 2**31)
                    finally: self.inf[u] -= 1
                from kaleido.common import nosur
                self.st["requests"] += 1; return [nosur(c.text) for c in r.choices]
            except Exception as e: print("BASEERR", u, str(e)[:100], flush=True); self.st["err"] += 1; await asyncio.sleep(5)
        return []
