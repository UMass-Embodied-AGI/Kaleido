"""the Video2Reaction comment labeler, re-implemented (the repo's src/automatic_annotation has the two prompts and the single-model
calls but no voting / aggregation). Three agents (Llama-3.1-8B-Instruct, Qwen2.5-14B-Instruct, DeepSeek-R1-Distill-Qwen-7B), each as in the repo:
raw prompt (no chat template), temperature 0, 200 tokens.
  stage 1: v4_comment_rephrase_prompt_few_shot.md -> <rephrased>; "None" = no reaction to the clip
  stage 2: v4_comment_reaction_extraction_prompt.md on the agent's own rephrase, JSON constrained to the repo's ReactionParsingOutput schema
Vote: a comment is kept when >= 2 agents rephrase it; a fine label is kept when >= 2 agents give it. Clip distribution = label counts over the
21 V2R classes (neutral and the 7 dropped GoEmotions classes ignored), normalised; a clip with no label gets none (scored as uniform).
Calls are cached (<out>.cache.jsonl), so a restart replays the finished ones.
python tasks/video2reaction/label.py --sections <sections.jsonl> --out <labels.json> --urls <url dir> [--top 100]
  <url dir>: the label-phase servers of scripts/serve.sh (urls_lab_llama.txt, urls_lab_qwen14.txt, urls_lab_r1.txt)   env KALEIDO_V2R_WORK"""
import sys; from pathlib import Path; W = Path(__file__).resolve().parent
WK = Path(__import__("os").environ.get("KALEIDO_V2R_WORK") or Path(__file__).resolve().parents[2] / "data/video2reaction/work")
import argparse, asyncio, json, re
from collections import Counter
from openai import AsyncOpenAI
ap = argparse.ArgumentParser(); ap.add_argument("--sections", required=True); ap.add_argument("--out", required=True); ap.add_argument("--top", type=int, default=100); ap.add_argument("--urls", required=True); A = ap.parse_args()
MT = json.load(open(WK / "meta.json"))
P1 = open(W / "prompts/v4_comment_rephrase_prompt_few_shot.md").read(); P2 = open(W / "prompts/v4_comment_reaction_extraction_prompt.md").read()   # the repo's two prompts
L1 = ["joy", "sadness", "anger", "surprise", "disgust", "fear", "neutral"]
L2 = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
      "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]
V2R = ["sadness", "disgust", "grief", "fear", "disapproval", "disappointment", "embarrassment", "nervousness", "annoyance", "anger", "confusion", "realization",
       "caring", "curiosity", "relief", "approval", "surprise", "excitement", "amusement", "admiration", "joy"]
SCHEMA = {"type": "object", "properties": {"high_level_reaction": {"type": "array", "items": {"enum": L1}}, "finer_grained_reaction": {"type": "array", "items": {"enum": L2}},
          "reaction_reason": {"type": "string"}, "reaction_reason_type": {"type": "array", "items": {"type": "string"}}},
          "required": ["high_level_reaction", "finer_grained_reaction", "reaction_reason", "reaction_reason_type"]}
AGENTS = {"llama": "meta-llama/Llama-3.1-8B-Instruct", "qwen14": "Qwen/Qwen2.5-14B-Instruct", "r1": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"}
CL = {a: [AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=600) for u in open(Path(A.urls) / f"urls_lab_{a}.txt").read().split()] for a in AGENTS}   # every server of the agent
import hashlib; CACHE = {}; CF_ = Path(A.out + ".cache.jsonl")
if CF_.exists():
    for l in open(CF_):
        try: r = json.loads(l); CACHE[r["k"]] = r["v"]
        except Exception: pass
INF = Counter(); SEM = asyncio.Semaphore(512); ST = Counter()   # 512 in flight per process (higher ran out of file descriptors)
async def comp(a, prompt, **kw):
    k = hashlib.sha1(json.dumps([a, prompt, kw], sort_keys=True).encode()).hexdigest()
    if k in CACHE: return CACHE[k]
    r = await _comp(a, prompt, **kw)
    if r is not None:
        CACHE[k] = r
        with open(CF_, "a") as f: f.write(json.dumps({"k": k, "v": r}) + "\n")
    return r
async def _comp(a, prompt, **kw):
    for t in range(6):
        try:
            async with SEM:
                i = min(range(len(CL[a])), key=lambda k: INF[a, k]); INF[a, i] += 1   # least-loaded server, picked once a slot is free
                try: r = await CL[a][i].completions.create(model=AGENTS[a], prompt=prompt, temperature=0.0, max_tokens=200, **kw)
                finally: INF[a, i] -= 1
            return r.choices[0].text
        except Exception as e: print("ERR", a, str(e)[:120], flush=True); ST["err"] += 1; await asyncio.sleep(2 + 3 * t)
    ST[f"{a}_gaveup"] += 1; return None   # counted apart from a real "None" rephrase
def rephrased(text):
    """the repo's extract_tag_text(random=True) on the agent's output: text between <rephrased> and the next tag; None for 'None' / no tag"""
    if text is None: return None
    m = re.search(r"<rephrased>(.*?)(<[^>]*>|$)", text, re.S)
    if not m: return None
    t = m.group(1).strip()
    return None if not t or t.lower().strip(" .") == "none" else t
async def agent(a, desc, comment):
    r = rephrased(await comp(a, P1.format(summary=desc, comment=comment), stop=["\nExample", "\nNow, analyze"]))
    if r is None: ST[f"{a}_none"] += 1; return None, []
    out = await comp(a, P2.format(clip_description=desc, rephrased_comment=r), extra_body={"structured_outputs": {"json": SCHEMA}})
    try: labs = [x for x in json.loads(out)["finer_grained_reaction"] if x in L2]
    except Exception:   # R1 under the JSON constraint pads with whitespace up to the 200-token cap: read the array it already wrote
        m = re.search(r'"finer_grained_reaction"\s*:\s*\[([^\]]*)\]', out or "")
        labs = [x for x in re.findall(r'"([a-z]+)"', m.group(1)) if x in L2] if m else []; ST[f"{a}_salvaged" if m else f"{a}_badjson"] += 1
    return r, labs
async def comment(desc, c):
    res = await asyncio.gather(*(agent(a, desc, c) for a in AGENTS)); kept = sum(r is not None for r, _ in res) >= 2
    votes = Counter(l for _, ls in res for l in set(ls)); labs = sorted(l for l, n in votes.items() if n >= 2) if kept else []
    return {"text": c, "kept": kept, "labels": labs, "agents": {a: {"rephrased": r, "labels": ls} for a, (r, ls) in zip(AGENTS, res)}}
async def clip(v, cs):
    rows = await asyncio.gather(*(comment(MT[v]["description"], c) for c in cs)); cnt = Counter(l for r in rows if r["kept"] for l in r["labels"] if l in V2R)
    tot = sum(cnt.values()); return {"dist": {k: n / tot for k, n in cnt.items()} if tot else {}, "n_in": len(cs), "n_kept": sum(r["kept"] for r in rows), "rows": rows}
async def main():
    S = [json.loads(l) for l in open(A.sections)]; todo = {s["pid"]: [c["text"] for c in s["comments"][:A.top]] for s in S}
    res = await asyncio.gather(*(clip(v, cs) for v, cs in todo.items())); out = dict(zip(todo, res))
    json.dump(out, open(A.out, "w"), ensure_ascii=False); n = len(out)
    print("clips", n, "comments/clip", round(sum(x["n_in"] for x in out.values()) / n, 1), "kept/clip", round(sum(x["n_kept"] for x in out.values()) / n, 1),
          "empty dists", sum(not x["dist"] for x in out.values()), dict(ST), flush=True)
asyncio.run(main())
