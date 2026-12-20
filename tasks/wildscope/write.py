"""WildSCOPE writer: the 10 readings of the S1 run (k200 first 10, facility-location order, sorted by reading count) each written into one
~60-word reply by the instruction model (ws_run.WRITE, T .7, 300 tokens), with the nearest raw S1 comment (raw.py) as the example line; a
reading about the thread itself (SKIP) is dropped. Calls are cached (<run>/cache_write.jsonl). No paid call.
python tasks/wildscope/write.py <run dir> <url spec> -> <run>/gen_s1w_<split>.json"""
import sys, json, asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import ws_run as W
from kaleido.llm import LM
from kaleido import config as CF
O, URLS = Path(sys.argv[1]), sys.argv[2]; SPLIT = (O / "split.txt").read_text().strip(); OUT = O / f"gen_s1w_{SPLIT}.json"; rows = [r for r in W.load_split(SPLIT) if (O / "k200" / f"{r['fid']}.json").exists()]; RAW = json.load(open(O / f"gen_s1raw_{SPLIT}.json"))
async def main():
    lm = LM(URLS, CF.LM_MODEL, cache=str(O / "cache_write.jsonl"))
    async def one(r):
        fid = r["fid"]; R = sorted(json.load(open(O / "k200" / f"{fid}.json"))["roots"][:10], key=lambda x: -x["count"]); ex = RAW[fid]
        outs = await asyncio.gather(*(lm.text([{"role": "user", "content": W.WRITE.format(sub=r["sub"], post=r["post_text"][:4000], note=x["note"], example=f'One simulated commenter in this group wrote: "{e}"\n')}], 300, .7, tag="w") for x, e in zip(R, ex)))
        return fid, [o.strip().strip('"') for o in outs if o.strip() and o.strip().upper().rstrip(".") != "SKIP"]
    res = dict(await asyncio.gather(*(one(r) for r in rows))); W.save(OUT, res)
    print("write threads", len(res), "replies/thread", round(float(np.mean([len(v) for v in res.values()])), 2), "median words", float(np.median([len(x.split()) for v in res.values() for x in v])), dict(lm.st), flush=True)
asyncio.run(main())
