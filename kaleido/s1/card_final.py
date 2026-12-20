"""The card (semantic caption): three steps, instruction model, frames at --max-soft soft tokens (per request, vLLM 0.30):
  1 draft  : the v3 card prompt (CARD_U3) (10 s segments) on the whole video (common.overview: <= 60 frames at 1 fps, 4 x 30 s sound,
             Whisper); retried when the segment count is far from duration / 10;
  2 refine : segment by segment IN ORDER, the segment's own frames at 1 fps + its sound (common.clips, the look tool's media) + its draft text
             + the previous segment's refined text -> a new description that REPLACES the draft one (fix errors, name things, looks, how people or
             animals use objects, what changed);
  3 overall: text only, the refined segments -> 1-2 sentences on what happens over the whole video (card["overall"], shown by card_text).
Checks: draft segments that start at or after the end of the video are dropped and the last one is cut at the
duration, segments are sorted, and too few segments after that means a retry; a rewritten segment that is
under 15 words of content (25 when it has any) once boilerplate sentences ("no new ...", "remains unchanged", "same as the previous segment") are removed, or nearly
the previous segment's text, is
rewritten once more at temperature .7, and if that fails too the draft text stays. Counts in "final_card"["checks"].
The state keeps turns = [the draft request with the video, the final card] + the steps in "final_card".
python -m kaleido.s1.card_final --state <out dir> --lm <url spec> --max-soft 560 --vids a,b"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, re
from openai import AsyncOpenAI
from kaleido import config as CF
from kaleido.common import safe_json, salvage
from kaleido.s1.common import clips, meta, overview, stim, transcript, urls, platform
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--lm", required=True); ap.add_argument("--max-soft", type=int, required=True)
ap.add_argument("--vids", required=True); A = ap.parse_args()
SD = Path(A.state); SD.mkdir(parents=True, exist_ok=True)
vids = A.vids.split(",")
SYS = "You run a simulation of a {platform} video's comment section. You watch the video, plan how a simulator (a model that continues the video's comment section as a web page) writes simulated comments, read what the simulated viewers wrote in summary, and map what real viewers will say."   # the orchestrator's system prompt ({platform}: the video's)
CARD_U3 = 'Watch the video above (frames with time labels, its sound, and the transcript). Write its card as JSON:\n{{"segments": [{{"start": <s>, "end": <s>, "visual": "...", "audio": "..."}}, ...]}}\nsegments: about 10 s each, covering the whole {dur} s, in order. visual = who is on screen (appearance, clothes), what they do, their faces, expressions and gestures, the setting, objects that matter, what changes, and any on-screen text (quoted); not just the captions. audio = what is said (verbatim from the transcript where it matters, fixing obvious transcription errors), who says it and how (tone, emotion), music, sound effects.\nDescribe only what is in the video; do not guess how viewers will react. ONLY the JSON.'   # the v3 card request (10 s segments)
K = {"SYS": SYS, "CARD_U3": CARD_U3}
REFINE = """Above: segment {t} of this video, every frame at 1 fps, then its sound. A first draft described it as:
"{draft}"
The previous segment ({tp}) is described as:
"{prev}"
Look at these frames closely and write this segment's description again, replacing the draft:
- fix anything the draft gets wrong, and keep what it gets right;
- name things exactly: what each object or animal is, what it is made of and how it is built, characters, logos, brands or text on clothes and products;
- how people look: face, hair and its color, makeup, clothes, sleeves, jewelry and accessories;
- what people or animals do, and how they use, hold, sit, stand or rest on objects (which part of the body touches what);
- what is new or different from the previous segment (a new look, makeup, outfit, object, version, step or result); do not repeat the previous segment's text;
- any on-screen text, quoted.
Describe only what is in the video; do not guess how viewers will react.
Return JSON {{"visual": "<the new description, at most 120 words>"}}. ONLY the JSON."""
OVERALL = """Below is a video card: what plays in each segment, in order.
{segs}
In 1-2 sentences, say what happens over the whole video: the main thread, how things change or progress from start to end, and the result. Only what the card says; do not guess how viewers will react.
Return JSON {{"overall": "..."}}. ONLY the JSON."""
CHK = {"retry": 0, "still_thin": 0, "kept_draft": 0}
CL = [AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=900, max_retries=1) for u in urls(A.lm)]; SEM = asyncio.Semaphore(int(__import__("os").environ.get("KALEIDO_CARD_CONC", "96"))); ST = {"calls": 0, "bad": 0, "tok_in": 0}; RR = [0]
async def ask(msgs, key, max_tokens, images=True, temperature=.3):
    """gemma-4-12B-it JSON call, the sampling settings of kaleido.s1.common.Chat (top_p .8, top_k 20, no thinking) + max_soft_tokens per request"""
    eb = {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}
    if images and __import__("os").environ.get("KALEIDO_NO_MAX_SOFT", "") != "1": eb["mm_processor_kwargs"] = {"max_soft_tokens": A.max_soft}   # Gemma 4 only
    from kaleido.s1.common import req_seed
    for a in range(4):
        RR[0] += 1; c = CL[RR[0] % len(CL)]
        if req_seed(msgs, a) is not None: eb["seed"] = req_seed([m for m in msgs if isinstance(m.get("content"), str)] or [{"key": key}], a)
        try:
            async with SEM:
                r = await c.chat.completions.create(model=__import__("os").environ.get("KALEIDO_IT_MODEL", "google/gemma-4-12B-it"), messages=msgs, max_tokens=max_tokens, temperature=temperature if a == 0 else .7, top_p=.8,
                                                    response_format={"type": "json_object"}, extra_body=eb)
            ST["calls"] += 1; ST["tok_in"] += r.usage.prompt_tokens if r.usage else 0
            j = safe_json(r.choices[0].message.content)
            if not (isinstance(j, dict) and key in j) and r.choices[0].finish_reason == "length": j = salvage(r.choices[0].message.content, (key,))
            if isinstance(j, dict) and j.get(key): return j
            ST["bad"] += 1
        except Exception as e: print("ERR", str(e)[:150], flush=True); await asyncio.sleep(3)
    return {}
def mmss(t): return f"{int(t // 60):02d}:{int(t % 60):02d}"
def f(x, d=0.):
    try: return float(x)
    except Exception: return d
def clean_segments(segs, dur):
    """drop segments past the video, cut the last at the duration, sort by start; returns (segments, n_dropped)"""
    ok = sorted((dict(s) for s in segs if f(s.get("start"), -1) >= 0 and f(s.get("start")) < dur - .5), key=lambda s: f(s.get("start")))
    for s in ok: s["end"] = min(max(f(s.get("end")), f(s.get("start"))), dur)
    return [s for s in ok if f(s["end"]) > f(s.get("start"))], len(segs) - len(ok)
BOILER = re.compile(r"\b(no (new|other|further|significant|notable) (actions?|objects?|changes?|elements?|details?)|no changes?\b|(remains?|stays?) (unchanged|the same)|same as (in )?the previous|nothing (new|changes))", re.I)
def words(t): return set(re.findall(r"[a-z']+", t.lower()))
def content(t):
    """the text without its boilerplate sentences ("The background remains the same." inside a full description is fine; a segment that is only that is not)"""
    return " ".join(x for x in re.split(r"(?<=[.!?])\s+", t) if not BOILER.search(x))
def bad(new, prev):
    """under 15 words of content, under 25 when the text also has boilerplate, or content nearly the previous segment's (word Jaccard > .8)"""
    c = content(new); w, p = words(c), words(content(prev)); n = len(c.split())
    return n < 15 or (n < 25 and c != new) or (bool(w) and bool(p) and len(w & p) / len(w | p) > .8)
async def one(v):
    f = SD / f"{v}.json"
    if f.exists(): return v, "cached"
    dur = float(stim(v)["duration"]); pre = meta(v) + "\n\nTranscript (Whisper, may contain errors):\n" + transcript(v) + "\n\nThe video:"
    req = [{"role": "system", "content": K["SYS"].replace("{platform}", platform(v))}, {"role": "user", "content": [{"type": "text", "text": pre}] + overview(v) + [{"type": "text", "text": K["CARD_U3"].format(dur=round(dur))}]}]
    want = max(1, round(dur / 10)); tries = []; dropped = 0
    for a in range(3):   # 1 draft (+ check: past-the-end segments dropped, then the count must be near duration / 10)
        d = await ask(req, "segments", 8000, temperature=.3 if a == 0 else .7)
        segs, dropped = clean_segments([s for s in d.get("segments", []) if isinstance(s, dict)], dur); tries.append((len(segs), dropped))
        if segs and want / 2 <= len(segs) <= 2 * want + 1: break
    draft = [dict(s) for s in segs]; out = [dict(s) for s in segs]
    for i, s in enumerate(out):   # 2 refine, in order
        try: s0, s1 = float(s.get("start", 0)), float(s.get("end", 0))
        except Exception: continue
        parts, spans = clips(v, [{"start": s0, "end": s1}])
        if not spans: continue
        prev, tp = (out[i - 1].get("visual", ""), f"{mmss(float(out[i - 1].get('start', 0) or 0))}-{mmss(float(out[i - 1].get('end', 0) or 0))}") if i else ("(none, this is the first segment)", "-")
        msgs = [{"role": "system", "content": K["SYS"].replace("{platform}", platform(v))}, {"role": "user", "content": [{"type": "text", "text": meta(v) + "\n\n"}] + parts + [{"type": "text", "text": REFINE.format(t=f"{mmss(s0)}-{mmss(s1)}", draft=s.get("visual", ""), tp=tp, prev=prev)}]}]
        tries_ = []
        for a in range(2):   # check: boilerplate-only / copy of the previous segment / too short -> once more at .7; then the attempt with the most content
            j = await ask(msgs, "visual", 600, temperature=.3 if a == 0 else .7); t = j.get("visual").strip() if isinstance(j.get("visual"), str) else ""
            if t: tries_.append(t)
            if t and not bad(t, prev if i else ""): break
            CHK["retry"] += 1
        else: CHK["still_thin"] += 1
        if tries_: s["visual"] = max(tries_, key=lambda t: (not bad(t, prev if i else ""), len(content(t).split())))
        else: CHK["kept_draft"] += 1
    segtxt = "\n".join(f"[{s.get('start')}-{s.get('end')}s] {s.get('visual', '')}" for s in out)   # 3 overall, text only
    o = await ask([{"role": "user", "content": OVERALL.format(segs=segtxt)}], "overall", 300, images=False)
    card = {"segments": out}
    if isinstance(o.get("overall"), str) and o["overall"].strip(): card["overall"] = o["overall"].strip()
    turns = [{"role": "user", "pre": pre, "media": "overview", "text": K["CARD_U3"].format(dur=round(dur))}, {"role": "assistant", "text": json.dumps(card, ensure_ascii=False)}]
    json.dump({"turns": turns, "card": card, "final_card": {"max_soft": A.max_soft, "draft_tries": tries, "draft": draft, "checks": {"dropped_past_end": dropped}}}, open(f, "w"), ensure_ascii=False, indent=1)
    return v, f"{len(out)} segments, {dur:.0f} s (draft tries (n, dropped past end) {tries}), overall {'yes' if 'overall' in card else 'no'}"
async def main():
    out = await asyncio.gather(*(one(v) for v in vids))
    for v, s in out: print(v, s, flush=True)
    print("final card calls", ST, "checks", CHK, flush=True)
asyncio.run(main())
