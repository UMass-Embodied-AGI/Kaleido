"""S1 shared pieces: the raw video as Gemma 4 input (frames, sound, Whisper transcript), the instruction model's chat client (vLLM, OpenAI API),
JSON replies with truncation salvage. The stimulus hooks (meta, overview, transcript, clips, stim, card_text) are the main experiment's; a
domain (kaleido/domain.py) replaces them for other inputs at the end of this module."""
import asyncio, base64, collections, io, json, os, sys, wave
from kaleido import config as CF
from kaleido.common import safe_json, salvage, bundle, nosur
PRE = CF.VIDEO_PRE   # <vid>/frames/%05d.jpg at 2 fps, audio.wav 16 kHz mono, asr.json (Whisper)
def _pre(v): return PRE / v
ORCH_MODEL = CF.LM_MODEL   # served name of the instruction model (env KALEIDO_IT_MODEL)
RUN_SEED = int(os.environ.get("KALEIDO_SEED", "0") or 0)   # run seed of the whole pipeline; 0 = unseeded requests as before
def req_seed(messages, attempt=0):
    """vLLM request seed for a chat call under KALEIDO_SEED: run seed x content of the request x retry, so a rerun with the same seed draws the same samples; None when KALEIDO_SEED is unset / 0"""
    if not RUN_SEED: return None
    import zlib; return (RUN_SEED * 1000003 + zlib.crc32(json.dumps(messages, sort_keys=True, default=str)[-20000:].encode()) + 7919 * attempt) % 2**31   # served name of the gemma-4-12B-it vLLM servers
ST = {}
def stim(v):
    if v not in ST: ST[v] = bundle(v)
    return ST[v]["stimulus"]
def mmss(s): return f"{int(s // 60):02d}:{int(s % 60):02d}"
def platform(v): return stim(v).get("platform") or "TikTok"   # the platform the prompts name: the video's own, TikTok when the field is empty
def meta(v):
    st = stim(v)
    return (f"Platform: {platform(v)}\nCreator: {st.get('creator') or '(unknown)'}\nCaption: {st.get('caption') or '(none)'}\n"
            f"Posted: {st.get('posted', '')}\nLength: {float(st['duration']):.0f}s")
def transcript(v):
    try: x = json.load(open(_pre(v) / "asr.json"))
    except OSError: return "(no transcript)"
    ls = [f"[{mmss(l['s'])}] {l['text'].strip()}" for l in x.get("lines", []) if l.get("text", "").strip()]
    return (f"(language: {x.get('language', '?')})\n" + "\n".join(ls)) if ls else "(no speech detected)"
def _frames(v): return sorted((_pre(v) / "frames").glob("*.jpg"))   # 2 fps: frame i is at i / 2 s
def _img(p): return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()}}
def _audio(v):
    with wave.open(str(_pre(v) / "audio.wav")) as w: return w.getframerate(), w.readframes(w.getnframes())
def _aud(sr, x, s0, s1):
    """s0..s1 of the sound as a wav part, padded with silence to 30 s (vLLM 0.27 Gemma 4 crashes on a batch of audios of different lengths)"""
    seg = x[int(s0 * sr) * 2:int(s1 * sr) * 2]; seg += b"\x00" * max(0, 30 * sr * 2 - len(seg)); b = io.BytesIO()
    with wave.open(b, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(seg)
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(b.getvalue()).decode(), "format": "wav"}}
def overview(v, max_frames=60, max_audio=4):
    """the whole video once: per 30 s window a time label, its frames (1 fps, thinned to max_frames overall) and, for the first max_audio windows,
    its sound (Gemma 4 audio <= 30 s per piece; the transcript covers the rest)"""
    fr = _frames(v); dur = float(stim(v)["duration"]); one = list(range(0, len(fr), 2))
    if len(one) > max_frames: one = [one[round(j * (len(one) - 1) / (max_frames - 1))] for j in range(max_frames)]
    sr, x = _audio(v); parts = []; nw = max(1, int(-(-max(dur, len(x) / 2 / sr) // 30)))
    for w0 in range(nw):
        lo, hi = 30 * w0, min(30 * (w0 + 1), dur)
        fs = [i for i in one if lo <= i / 2 < hi]
        if not fs and w0 >= max_audio: continue
        parts.append({"type": "text", "text": f"[{mmss(lo)}-{mmss(hi)}]" + (" frames:" if fs else "")})
        parts += [_img(fr[i]) for i in fs]
        if w0 < max_audio and hi - lo >= 1: parts += [{"type": "text", "text": "sound:"}, _aud(sr, x, lo, hi)]
    return parts
def clips(v, looks):
    """moments the orchestrator asked to see again (<= 3, <= 30 s each): every frame at 1 fps, then the sound; returns parts, spans"""
    fr = _frames(v); dur = float(stim(v)["duration"]); sr, x = _audio(v); parts, spans = [], []
    for lk in looks[:3]:
        try: s0 = max(0., float(lk["start"])); s1 = min(dur, float(lk["end"]), s0 + 30)
        except Exception: continue
        if s1 - s0 < 1: continue
        spans.append(f"{mmss(s0)}-{mmss(s1)}"); parts.append({"type": "text", "text": f"Moment {len(spans)} ({spans[-1]}), frames then sound:"})
        parts += [_img(fr[i]) for i in range(int(s0) * 2, min(len(fr), int(s1) * 2), 2)] + [_aud(sr, x, s0, s1)]
    return parts, spans
_URLS = {}
def urls(spec):
    """endpoint list: "u1,u2" or "@file" (one URL per line, re-read every 30 s so servers on new holds join and ended ones leave)"""
    import time
    if not spec.startswith("@"): return spec.split(",")
    t, us = _URLS.get(spec, (0, []))
    if time.time() - t > 30:
        try: us = [x.strip() for x in open(spec[1:]) if x.strip()] or us
        except OSError: pass
        _URLS[spec] = (time.time(), us)
    return us
def _conn_error(e): return any(k in str(e) for k in ("onnect", "imed out", "imeout", "refused", "reset", "502", "503"))
class Chat:
    """gemma-4-12B-it, round robin over endpoints; json(messages) -> dict (or {} after retries); a reply cut by max_tokens keeps its complete items"""
    def __init__(self, spec, concurrency=96):
        self.spec = spec; self.cl = {}; self.sem = asyncio.Semaphore(concurrency); self.rr = 0; self.st = collections.Counter(); self.inf = collections.Counter()
    def client(self):
        """the endpoint with the fewest requests in flight (fast GPUs take more); returns (client, url)"""
        from openai import AsyncOpenAI
        us = urls(self.spec); self.rr += 1; u = min(us, key=lambda x: (self.inf[x], (us.index(x) - self.rr) % len(us)))
        if u not in self.cl: self.cl[u] = AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=14400, max_retries=0)
        return self.cl[u], u
    async def json(self, messages, keys, max_tokens=6000, temperature=.7, retries=4, need=None):
        need = keys[:1] if need is None else need   # () = any reply that has one of the keys
        a = waits = 0
        while a < retries:
            try:
                async with self.sem:
                    c, u = self.client(); self.inf[u] += 1
                    try: r = await c.chat.completions.create(model=ORCH_MODEL, messages=messages, max_tokens=max_tokens, temperature=temperature if a == 0 else max(temperature, .7), **({"seed": req_seed(messages, a)} if RUN_SEED else {}),
                                                        top_p=.8, response_format={"type": "json_object"}, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})
                    finally: self.inf[u] -= 1
                if r.usage: self.st["tok_in"] += r.usage.prompt_tokens; self.st["tok_out"] += r.usage.completion_tokens
                ch = r.choices[0]; txt = nosur(ch.message.content or ""); j = safe_json(txt)
                if not (isinstance(j, dict) and any(k in j for k in keys)) and ch.finish_reason == "length": j = salvage(txt, keys); self.st["salvaged"] += bool(j)
                j = nosur(j)
                if isinstance(j, dict) and any(k in j for k in keys) and all(j.get(k) for k in need): self.st["ok"] += 1; return j   # need: keys that must be non-empty
                self.st["bad"] += 1
            except Exception as e:
                print("ERR", str(e)[:120], flush=True); self.st["err"] += 1
                if _conn_error(e) and waits < 60: waits += 1; await asyncio.sleep(20); continue   # a server restarting: wait (~20 min) instead of giving up
                await asyncio.sleep(3)
            a += 1
        return {}
def card_text(v, card, bg=True):
    """the orchestrator's card as the text the card-reading simulator sees, in the place of the frames"""
    seg = [f"[{float(s.get('start', 0)):.0f}-{float(s.get('end', 0)):.0f}s] {s.get('visual', '')} | you hear: {s.get('audio', '')}" for s in card.get("segments", []) if isinstance(s, dict)]
    out = meta(v) + "\n\nWhat plays, in order:\n" + "\n".join(seg)
    if card.get("overall"): out += "\n\nOverall: " + str(card["overall"])   # final card (absent on every earlier card -> unchanged)
    b = [x for x in card.get("background", []) if isinstance(x, dict) and x.get("item")] if bg else []   # card round 2
    return out + ("\n\nBackground (what viewers may know):\n" + "\n".join(f'- {x["item"]}: {x.get("explain", "")}' for x in b) if b else "")

from kaleido import domain as _DM
if hasattr(_DM.D, "install"): _DM.D.install(sys.modules[__name__])
