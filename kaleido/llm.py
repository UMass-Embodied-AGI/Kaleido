"""Small async chat client for the vLLM servers (used by the writers of the downstream tasks).
LM(spec, model): spec = "url[,url]" or "@file" (re-read every 30 s, so servers can be added / dropped while a run goes); least-in-flight
dispatch; text() and json(); optional disk cache (sha1 of model + messages + params -> reply) so interrupted runs resume for free."""
import asyncio, collections, hashlib, json, os, re, time
from pathlib import Path
from openai import AsyncOpenAI
GEMMA = "google/gemma-4-12B-it"
def parse_json(s):
    s = re.sub(r"<think>.*?</think>", "", s or "", flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.S)
    if m: s = m.group(1)
    for a, b in (("{", "}"), ("[", "]")):
        i, j = s.find(a), s.rfind(b)
        if i >= 0 and j > i:
            try: return json.loads(s[i:j + 1])
            except Exception:
                try: return json.loads(re.sub(r",\s*([}\]])", r"\1", s[i:j + 1]))
                except Exception: pass
    return None
class LM:
    def __init__(self, spec, model=GEMMA, concurrency=128, cache=None, think=False):
        self.spec, self.model, self.think = spec, model, think; self.sem = asyncio.Semaphore(concurrency); self.cl = {}; self.inf = collections.Counter()
        self.st = collections.Counter(); self._urls, self._t = [], 0; self.cache = {}; self.cf = None
        if cache:
            self.cf = Path(cache)
            if self.cf.exists():
                for l in open(self.cf):
                    try: r = json.loads(l); self.cache[r["k"]] = r["v"]
                    except Exception: pass
    def urls(self):
        if not self.spec.startswith("@"): return self.spec.split(",")
        if time.time() - self._t > 30 or not self._urls:
            try: self._urls = sorted({u.strip() for u in open(self.spec[1:]) if u.strip()}) or self._urls
            except Exception: pass
            self._t = time.time()
        return self._urls
    def pick(self):
        us = self.urls(); u = min(us, key=lambda x: self.inf[x])
        if u not in self.cl: self.cl[u] = AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=600)
        return u
    async def _call(self, messages, max_tokens, temperature, json_mode):
        extra = {"chat_template_kwargs": {"enable_thinking": self.think}}
        for a in range(5):
            u = self.pick(); self.inf[u] += 1
            try:
                async with self.sem:
                    kw = dict(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature if a == 0 else max(temperature, .7), extra_body=extra)
                    if json_mode: kw["response_format"] = {"type": "json_object"}
                    r = await self.cl[u].chat.completions.create(**kw)
                if r.usage: self.st["tok_in"] += r.usage.prompt_tokens; self.st["tok_out"] += r.usage.completion_tokens
                from kaleido.common import nosur
                return nosur(r.choices[0].message.content or "")
            except Exception as e:
                self.st["err"] += 1; print("LMERR", u, str(e)[:100], flush=True); await asyncio.sleep(3 + 3 * a)
            finally: self.inf[u] -= 1
        return ""
    def _key(self, messages, max_tokens, temperature, tag):
        return hashlib.sha1(json.dumps([self.model, messages, max_tokens, temperature, tag], ensure_ascii=False).encode()).hexdigest()
    def _put(self, k, v):
        self.cache[k] = v
        if self.cf:
            with open(self.cf, "a") as f: f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
    async def text(self, messages, max_tokens=200, temperature=.8, tag=""):
        k = self._key(messages, max_tokens, temperature, tag)
        if k in self.cache: self.st["cached"] += 1; return self.cache[k]
        t = (await self._call(messages, max_tokens, temperature, False)).strip(); self.st["ok"] += bool(t); self._put(k, t); return t
    async def json(self, messages, max_tokens=2000, temperature=0.0, check=None, tag=""):
        k = self._key(messages, max_tokens, temperature, "json" + tag)
        if k in self.cache: self.st["cached"] += 1; return self.cache[k]
        for a in range(3):
            j = parse_json(await self._call(messages, max_tokens, temperature if a == 0 else .7, True))
            try: good = j is not None and (check is None or bool(check(j)))
            except Exception: good = False
            if good: self.st["ok"] += 1; self._put(k, j); return j
            self.st["bad"] += 1
        return None
