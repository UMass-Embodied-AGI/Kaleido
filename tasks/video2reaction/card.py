"""Card of a movie clip from its key frames (the main card reads frames + sound, which these clips lack): segments + overall, the fields of
kaleido/s1/card_final.py. Segment times the model writes as "mm:ss" are turned into seconds.
KALEIDO_DOMAIN=movie_clip python tasks/video2reaction/card.py --state <run>/state --lm <url spec> --vids a,b"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, re
from kaleido.s1.common import Chat, overview, meta
P = """Above: key frames of a movie clip, with time labels. {m}

Describe what plays, so that someone who cannot see it can follow it: who is on screen, what they do, the setting, any text on screen, and what makes the moment striking.
Return JSON {{"segments": [{{"start": <seconds>, "end": <seconds>, "visual": "..."}}, ...], "overall": "<1-2 sentences: what this clip is and what happens>"}} with 3 to 6 segments in order. ONLY the JSON."""
def sec(x):
    if isinstance(x, (int, float)): return x
    s = str(x).strip().lower().rstrip("s").strip()
    try: return float(s)
    except ValueError: pass
    if re.fullmatch(r"\d+(:\d{1,2}){1,2}(\.\d+)?", s):
        t = 0.0
        for p in s.split(":"): t = t * 60 + float(p)
        return t
    return 0.0
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--lm", required=True); ap.add_argument("--vids", required=True); A = ap.parse_args(); SD = Path(A.state); SD.mkdir(parents=True, exist_ok=True)
async def main():
    ch = Chat(A.lm, concurrency=64); bad = 0
    async def one(v):
        nonlocal bad
        f = SD / f"{v}.json"
        if f.exists(): return
        j = await ch.json([{"role": "user", "content": overview(v) + [{"type": "text", "text": P.format(m=meta(v))}]}], ("segments",), max_tokens=1500, temperature=.2)
        if not j.get("segments"): bad += 1; j = {"segments": [], "overall": ""}
        segs = [{**s, "start": sec(s.get("start", 0)), "end": sec(s.get("end", 0))} for s in j.get("segments", []) if isinstance(s, dict)]
        u = {"role": "user", "pre": meta(v) + "\n\nThe clip (key frames with time labels):", "media": "overview", "text": "Watch the clip above. Its YouTube comment section will be simulated next."}
        json.dump({"turns": [u, {"role": "assistant", "text": "I have watched the clip."}], "card": {"segments": segs, "overall": str(j.get("overall", ""))}}, open(f, "w"), ensure_ascii=False, indent=1)
    import os; vids = (open(A.vids).read().strip() if os.path.isfile(A.vids) else A.vids).split(",")   # os.path: a long csv is not a path
    await asyncio.gather(*(one(v) for v in vids)); print("cards", len(vids), "failed", bad, flush=True)
asyncio.run(main())
