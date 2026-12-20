"""Video2Reaction writer after the S1 read-out: each of the first 100 read-out comments of a clip is written into one full YouTube comment by
the instruction model (T .7), from the clip's card (key-frame segments + overall) and description: same reaction and point, nothing added
(raw S1 comments are short fragments that the labelers often cannot read). Calls are cached (<out>.cache.jsonl); failed calls keep the raw text.
python tasks/video2reaction/write.py <run>/v2r_draw.jsonl <run>/state <url spec> <run>/v2r_write.jsonl   (env KALEIDO_V2R_WORK, KALEIDO_IT_MODEL)"""
import sys, os, json, asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from kaleido.llm import LM
from kaleido import config as CF
SIN, SD, URLS, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
MT = json.load(open(Path(os.environ.get("KALEIDO_V2R_WORK") or CF.V2R / "work") / "meta.json"))
WRITE = """YouTube movie clip ({dur:.0f} s). The channel's description: {desc}
What plays, from the key frames:
{segs}
Overall: {overall}

A viewer under this clip left this comment: "{raw}"

Write this viewer's comment as it would be posted under the clip on YouTube, one or two sentences: the same reaction and the same point, stated fully enough that a reader knows how the viewer feels and what in the clip or the movie it is about (the character, line, action or detail they mean). Keep the viewer's voice. Do not add a feeling or a point the comment does not have. Plain text only, no quotation marks."""
async def main():
    lm = LM(URLS, CF.LM_MODEL, concurrency=256, cache=str(OUT.with_suffix(".cache.jsonl"))); rows = [json.loads(l) for l in open(SIN)]
    async def one(r):
        v = r["pid"]; card = json.load(open(SD / f"{v}.json"))["card"]
        segs = "\n".join(f"[{float(s.get('start', 0)):.0f}-{float(s.get('end', 0)):.0f}s] {s.get('visual', '')}" for s in card.get("segments", []) if isinstance(s, dict))
        base = dict(dur=MT[v]["duration"], desc=MT[v]["description"], segs=segs, overall=card.get("overall", ""))
        outs = await asyncio.gather(*(lm.text([{"role": "user", "content": WRITE.format(raw=c["text"], **base)}], 160, .7, tag="v2rw") for c in r["comments"]))
        return {**r, "system": "s1write", "comments": [{"text": (o.strip().strip('"') or c["text"]), "raw": c["text"]} for o, c in zip(outs, r["comments"])]}
    res = await asyncio.gather(*(one(r) for r in rows))
    with open(OUT, "w") as f:
        for r in res: f.write(json.dumps(r, ensure_ascii=True) + "\n")
    L = [len(c["text"].split()) for r in res for c in r["comments"]]; R0 = [len(c["raw"].split()) for r in res for c in r["comments"]]
    print("written clips", len(res), "comments", len(L), "median words", float(np.median(L)), "(raw", float(np.median(R0)), ") empty->raw", sum(c["text"] == c["raw"] for r in res for c in r["comments"]), dict(lm.st), flush=True)
asyncio.run(main())
