"""Thin agent framework: the model decides in a loop which tool to call and when to stop; the program only executes tools and records a trace.
Tool(name, description, parameters, fn): fn(args, ctx) -> (content, done). content = text or OpenAI content parts (frames, sound); done = the run ends after this call.
Agent(system, tools, max_turns): max_turns is only a safety cap. Native tool calling (vLLM --enable-auto-tool-choice, --tool-call-parser
gemma4 / hermes); tool results go back as role tool messages. Used by kaleido/s1/react_agent.py (first list) and tree_agent.py (small loop)."""
import asyncio, json, os, re, time
from dataclasses import dataclass, field
from typing import Any, Callable
from openai import AsyncOpenAI
from kaleido import config as CF
MODEL = CF.LM_MODEL   # served name of the tool-calling instruction model (env KALEIDO_IT_MODEL)
NOSOFT = os.environ.get("KALEIDO_NO_MAX_SOFT", "") == "1"   # Gemma 4 only: per-request max_soft_tokens
def _RS(msgs, turn):   # request seed under KALEIDO_SEED (None = unseeded, the old behaviour)
    from kaleido.s1.common import req_seed; return req_seed([m for m in msgs if isinstance(m, dict) and isinstance(m.get("content"), str)], turn)
THOUGHT = re.compile(r"<\|channel>.*?<channel\|>", re.S)
@dataclass
class Tool:
    name: str; description: str; parameters: dict; fn: Callable
    def schema(self): return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}
@dataclass
class Agent:
    system: str; tools: list; max_turns: int = 40; max_tokens: int = 1500; temperature: float = .3; max_soft: int = 140; think_first: bool = False; force_after_text: bool = False; max_context: int = 60000; first_max_tokens: int = 6000; nudge: str = "Continue with the tools. Call finish when you are done."
class Pool:
    """least-loaded client over tool-calling servers; spec = "u1,u2" or "@file" (re-read before every try, so restarted servers rejoin).
    Connection errors (a server restarting) are retried for ~20 min, other errors 5 times."""
    def __init__(s, spec, conc=64):
        s.spec = spec if isinstance(spec, str) else ",".join(spec); s.urls = urls(s.spec); s.cl = {}; s.inf = {}; s.sem = asyncio.Semaphore(conc * max(1, len(s.urls)))
    async def chat(s, **kw):
        err = ""
        for a in range(60):
            cur = urls(s.spec) or s.urls; s.urls = cur
            for u in cur:
                if u not in s.cl: s.cl[u] = AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=900, max_retries=0); s.inf[u] = 0
            async with s.sem:
                u = min(s.urls, key=lambda x: s.inf.get(x, 0)); s.inf[u] = s.inf.get(u, 0) + 1
                try: return await s.cl[u].chat.completions.create(**kw)
                except Exception as e: err = str(e)[:300]; print("LMERR", u, err, flush=True)
                finally: s.inf[u] -= 1
            conn = any(k in err for k in ("onnect", "imed out", "imeout", "refused", "reset", "502", "503"))
            if a >= 4 and not conn: break
            await asyncio.sleep(min(20, 3 * (a + 1)))
        raise RuntimeError(err)
def salvage_call(text):
    """a reaction tool call cut by max_tokens ('<tool_call> {"name": "add_reactions", "arguments": {"items": ["a", "b", ...'; Qwen2-7B / Qwen2.5-VL
    keep extending one list) -> one call with its first 15 complete items; other tools are not salvaged (Gemma never hits this)"""
    from types import SimpleNamespace as NS
    t = (text or "").strip(); m = re.match(r'<tool_call>\s*\{\s*"name"\s*:\s*"(add_reactions|remove_reactions)"', t)
    if not m: return []
    k = t.find('"items"'); items = list(dict.fromkeys(re.findall(r'"((?:[^"\\]|\\.)+)"\s*[,\]]', t[k:] if k >= 0 else "")))[:15]
    if not items: return []
    print("SALVAGED", m.group(1), len(items), flush=True)
    return [NS(id=f"salv{abs(hash(t)) % 10**8}", type="function", function=NS(name=m.group(1), arguments=json.dumps({"items": items}, ensure_ascii=False)))]
def urls(spec):
    """url spec: u1,u2 or @file (one url per line)"""
    xs = open(spec[1:]).read().split() if spec.startswith("@") else spec.split(",")
    return [x.strip() for x in xs if x.strip()]
def brief(content):
    """text of a tool result for the trace, media as a count"""
    if isinstance(content, str): return content
    n = C = 0; t = []
    for p in content:
        if p["type"] == "text": t.append(p["text"])
        elif p["type"] == "image_url": n += 1
        else: C += 1
    return " ".join(t) + f" [{n} frames, {C} sound]"
def _text_calls(raw, by, ti):
    """(KALEIDO_TOOL_TEXT_FALLBACK=1 only): tool calls the model wrote as text ({"name": <tool>, "arguments": {...}} objects,
    with or without <tool_call> tags or stray special tokens) -> objects shaped like vLLM tool_calls; only names of this agent's tools"""
    import json as _j, types as _t
    s = re.sub(r"<\|[a-z_]+\|>|</?tool_call>", " ", raw or ""); dec = _j.JSONDecoder(); out = []; i = 0
    while True:
        i = s.find("{", i)
        if i < 0: break
        try: o, j = dec.raw_decode(s, i)
        except ValueError: i += 1; continue
        if isinstance(o, dict) and o.get("name") in by and isinstance(o.get("arguments", {}), (dict, str)):
            a = o.get("arguments", {}); a = a if isinstance(a, str) else _j.dumps(a, ensure_ascii=False)
            out.append(_t.SimpleNamespace(id=f"tc{ti}_{len(out)}", function=_t.SimpleNamespace(name=o["name"], arguments=a)))
        i = j
    return out
async def run(agent, pool, first, ctx, prior=()):
    """first: content of the first user message. Returns the trace: turns [{text, calls: [{name, args, result}], tok_in}], ended (tool | cap)"""
    by = {t.name: t for t in agent.tools}; schemas = [t.schema() for t in agent.tools]
    msgs = [{"role": "system", "content": agent.system}, *prior, {"role": "user", "content": first}]; turns = []; ended = "cap"; nudges = 0; must = False; t0 = time.time()
    for ti in range(agent.max_turns):
        think = agent.think_first and ti == 0
        if ctx.get("tok_in", 0) > agent.max_context: ended = "context_full"; break
        r = await pool.chat(model=MODEL, messages=msgs, **({"seed": _RS(msgs, ti)} if _RS(msgs, ti) is not None else {}), tools=schemas, tool_choice="required" if must else "auto", max_tokens=agent.first_max_tokens if think else agent.max_tokens, temperature=agent.temperature, top_p=.8, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": think}, **({} if NOSOFT else {"mm_processor_kwargs": {"max_soft_tokens": agent.max_soft}})})
        from kaleido.common import nosur
        m = r.choices[0].message; raw = nosur(m.content or ""); th = THOUGHT.search(raw); text = THOUGHT.sub("", raw).strip(); calls = m.tool_calls or salvage_call(text); ctx["tok_in"] = r.usage.prompt_tokens if r.usage else 0
        turn = {"text": text, "thought": (th.group(0)[:6000] if th else ""), "reasoning": str(getattr(m, "reasoning", None) or "")[:6000], "calls": [], "tok_in": ctx["tok_in"], "finish": r.choices[0].finish_reason}; turns.append(turn)
        if not calls and os.environ.get("KALEIDO_TOOL_TEXT_FALLBACK"): calls = _text_calls(raw, by, ti); turn["text_fallback"] = len(calls)   # calls written as text
        if not calls:
            nudges += 1; must = agent.force_after_text; msgs += [{"role": "assistant", "content": text or "(no reply)"}, {"role": "user", "content": agent.nudge}]; turn["nudged"] = True
            if nudges > 3: ended = "no_tool_calls"; break
            continue
        must = False; msgs.append({"role": "assistant", "content": text or None, "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]}); done = False
        for c in calls:
            name = c.function.name
            try: args = nosur(json.loads(nosur(c.function.arguments or "{}")))
            except Exception: args = None
            if name not in by: content, d = f"Unknown tool {name}. Tools: {', '.join(by)}.", False
            elif not isinstance(args, dict): content, d = "Arguments were not valid JSON.", False
            else:
                try: content, d = await by[name].fn(args, ctx)
                except Exception as e: content, d = f"Tool error: {str(e)[:200]}", False
            content = nosur(content); msgs.append({"role": "tool", "tool_call_id": c.id, "name": name, "content": content}); turn["calls"].append({"name": name, "args": args, "result": brief(content)[:2000], "done": d}); done = done or d
        if done: ended = "finish"; break
    return {"turns": turns, "ended": ended, "seconds": round(time.time() - t0, 1)}
