"""LLM stage of Coverage: reaction clustering of each 20-comment reference half, then per candidate section and per reaction the
grade of the best simulated comment. Every call is cached under CACHE/react/.

  clustering  one judge, OSB_JUDGE_URL serving OSB_JUDGE_MODEL (Qwen/Qwen3.8-27B-FP8), thinking off, T = 0, JSON mode. It only
              reads the real comments, so it runs once per dataset (clusters*.jsonl) and is shared by every system.
  matching    a jury of three small judges from three families (JURY), each graded on its own (jury_<name>.jsonl);
              a reaction's level is the median of the three (unmatched = 0), i.e. a majority vote on none / partial / same.
              OSB_JURY="gptoss20=<url>,qwen9=<url>,llama8=<url>" (bench.sh sets it from the score-phase servers).
Why a jury: single small judges disagree in leniency (Llama-3.1-8B alone gives the generic and wrong-video anchors .25); the median
keeps the anchors at or below a 27B judge's and keeps the system ranking.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re

from opensocial_bench.refs import ORDERS, REFS

MODEL = os.environ.get("OSB_JUDGE_MODEL", "Qwen/Qwen3.8-27B-FP8")
REACT_VERSION = "react_v1"
# jury: served model name -> request kind (Qwen: thinking off; gpt-oss: low reasoning effort, extra tokens; others: JSON mode)
JURY = {"gptoss20": "gptoss", "qwen9": "qwen", "llama8": "plain"}   # openai/gpt-oss-20b, Qwen/Qwen3.5-9B, meta-llama/Llama-3.1-8B-Instruct

CLUSTER_SYSTEM = """You group the REAL comments of one short video into distinct reactions.
A reaction is one thing the audience says: the same target in the video AND the same point or intent. Paraphrases, slang, emoji variants and translations of the same point are one reaction. Two comments about the same target that make different points are different reactions.
Generic comments with no content tied to this video (bare praise, bare laughter or emoji, "wow", "real", "first") form reactions by speech act: all bare laughter is one reaction, all bare praise is one reaction, congratulations is one reaction.
Every comment belongs to exactly one reaction. Many reactions have a single comment.
Return ONLY a JSON object {"reactions": [{"label": "<the shared point in <= 12 words>", "members": [<comment numbers>]}, ...]}."""

CLUSTER_USER = """Video: {desc}

REAL comments:
{real}"""

JUDGE_SYSTEM = """You audit whether a SIMULATED comment section expresses the reactions found in the REAL comment section of the same short video. The real reactions are given as groups of real comments that say the same thing. For every real reaction, find the single simulated comment that best expresses it and grade the match.

First classify each reaction and each simulated comment as GENERIC or SPECIFIC.
- GENERIC: carries no content tied to this video — bare praise ("so good", "love this", "amazing"), bare laughter or emoji ("😂😂", "LMAO", "🔥🔥🔥"), "wow", "real", "first", "facts".
- SPECIFIC: mentions or clearly refers to anything particular — a person, body part, action, object, product, place, number, moment, song, claim, question, or joke about something.

Levels:
- "same": the simulated comment expresses this reaction — same target AND same point or intent. Paraphrases, slang, emoji variants and translations count.
  A GENERIC reaction is "same" only with a GENERIC simulated comment of the same speech act: congratulating = congratulating, laughing = laughing, bare praise = bare praise.
- "partial": both are SPECIFIC and react to the same specific target in the video but make a different point about it.
- null: everything else. A GENERIC comment never expresses a SPECIFIC reaction, whatever the tone. Sharing only sentiment or broad topic is null.

Examples (real reaction <-> simulated):
  [Congratulations!!! | so happy for you two] <-> "So happy for you guys 🥹"            same
  [what song is this | song name?] <-> "this song goes hard"                            partial (the song)
  [Those strides are majestic 🔥] <-> "🔥🔥🔥"                                          null (specific vs generic)
  [Hope it's a girl] <-> "Congrats!!"                                                   null (different reaction)
  [that belt is part of your personality] <-> "fit check 💀"                            null (broad topic only)

Each simulated letter may be used at most once in the whole answer. Most reactions have no match."""

JUDGE_USER = """Video: {desc}

REAL reactions (each = real comments that say the same thing):
{reactions}

SIMULATED comments:
{sim}

Return a JSON object {{"matches": [{{"reaction_id": <number>, "sim_id": "<letter or null>", "level": "same|partial|null"}}, ...]}} with one entry per real reaction. Respond with ONLY the JSON object."""


def jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def react_key(p, ref, clusters, X, order):
    return hashlib.sha1(json.dumps([REACT_VERSION, p, ref, clusters, X, order], ensure_ascii=False).encode()).hexdigest()


def load_clusters(cache):
    return {(r["pid"], r["ref"]): r["clusters"] for f in (cache / "react").glob("clusters*.jsonl") for r in jsonl(f)}


def load_single(cache, pattern="judge*.jsonl"):
    return {r["key"]: r["matched"] for f in (cache / "react").glob(pattern) for r in jsonl(f)}


def load_judgments(cache):
    """call key -> [[reaction index, "same" | "partial"], ...]: per-reaction median of the JURY, only keys every member graded."""
    per = [load_single(cache, f"jury_{n}.jsonl") for n in JURY]
    out = {}
    for k in set.intersection(*(set(j) for j in per)):
        lv = [{i: (1.0 if l == "same" else .5) for i, l in j[k]} for j in per]
        med = {i: sorted(d.get(i, 0.0) for d in lv)[len(lv) // 2] for i in set().union(*lv)}
        out[k] = [[i, "same" if v == 1.0 else "partial"] for i, v in sorted(med.items()) if v > 0]
    return out


def extract_json(raw):
    """First JSON object/array in a completion, tolerating fences and prose; salvages a truncated array."""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    starts = [(raw.find(c), c) for c in "[{" if raw.find(c) >= 0]
    if starts:
        start, open_ch = min(starts)
        close_ch = "]" if open_ch == "[" else "}"
        depth, in_str, esc, last_elem_end = 0, False, False, -1
        for i in range(start, len(raw)):
            c = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c in "[{":
                depth += 1
            elif c in "]}":
                depth -= 1
                if depth == 1 and open_ch == "[":
                    last_elem_end = i
                if depth == 0 and c == close_ch:
                    return json.loads(raw[start:i + 1], strict=False)
        if open_ch == "[" and last_elem_end > start:
            return json.loads(raw[start:last_elem_end + 1] + "]", strict=False)
    return json.loads(raw, strict=False)


async def llm(client, sem, system, user, max_tokens, model=MODEL, kind="qwen"):
    kw = dict(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0.0)
    if kind == "gptoss":
        kw.update(max_tokens=max_tokens + 4000, reasoning_effort="low")
    else:
        kw.update(max_tokens=max_tokens, response_format={"type": "json_object"})
        if kind == "qwen":
            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    for _ in range(3):
        try:
            async with sem:
                r = await client.chat.completions.create(**kw)
            return extract_json(r.choices[0].message.content or "")
        except Exception:  # noqa: BLE001
            continue
    return None


def parse_clusters(data, R):
    """Judge output -> [{label, members: [texts]}]; comments the judge left out become singleton reactions."""
    seen, out = set(), []
    for r in (data.get("reactions") if isinstance(data, dict) else data) or []:
        try:
            mem = [int(i) - 1 for i in r.get("members", [])]
        except (TypeError, ValueError):
            continue
        mem = [i for i in mem if 0 <= i < len(R) and i not in seen]
        if mem:
            seen.update(mem)
            out.append({"label": str(r.get("label", ""))[:120], "members": [R[i] for i in mem]})
    out += [{"label": "", "members": [R[i]]} for i in range(len(R)) if i not in seen]
    return out


def show_reactions(C):
    return "\n".join(f"{i + 1}. [" + " | ".join(m[:150] for m in c["members"][:4]) + "]" for i, c in enumerate(C))


def graders():
    """[(name, url, model, kind, cache file)]: the JURY from OSB_JURY."""
    jury = os.environ.get("OSB_JURY")
    if not jury:
        raise SystemExit("OSB_JURY is not set (gptoss20=<url>,qwen9=<url>,llama8=<url>)")
    urls = dict(x.split("=", 1) for x in jury.split(","))
    missing = [n for n in JURY if n not in urls]
    if missing:
        raise SystemExit(f"OSB_JURY lacks {missing}")
    return [(n, urls[n], n, JURY[n], f"jury_{n}.jsonl") for n in JURY]


async def react(bench, cache):
    from openai import AsyncOpenAI
    rdir = cache / "react"
    rdir.mkdir(parents=True, exist_ok=True)
    clus = load_clusters(cache)
    fails = 0
    todo = [(p, ref) for p in bench.eval_pids for ref in REFS if (p, ref) not in clus]
    if todo:
        client = AsyncOpenAI(base_url=os.environ["OSB_JUDGE_URL"], api_key="EMPTY", timeout=900)
        sem = asyncio.Semaphore(96)

        async def cluster(p, ref):
            nonlocal fails
            R = bench.half(p, ref)
            real = "\n".join(f'{i + 1}. "{t}"' for i, t in enumerate(R))
            d = await llm(client, sem, CLUSTER_SYSTEM, CLUSTER_USER.format(desc=bench.desc[p], real=real), 60 * len(R) + 300)
            if d is None:
                fails += 1
                return
            clus[(p, ref)] = parse_clusters(d, R)
            with (rdir / "clusters.jsonl").open("a") as f:
                f.write(json.dumps({"pid": p, "ref": ref, "clusters": clus[(p, ref)]}, ensure_ascii=False) + "\n")
        await asyncio.gather(*(cluster(p, ref) for p, ref in todo))
        await client.close()
    print(f"[react] clusters {len(clus)} ({len(todo)} new), failures {fails}", flush=True)
    await asyncio.gather(*(grade(bench, rdir, clus, *g) for g in graders()))


async def grade(bench, rdir, clus, name, url, model, kind, fname):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=url, api_key="EMPTY", timeout=900)
    sem = asyncio.Semaphore(96)
    have = set(load_single(rdir.parent, fname))
    fails = 0
    jobs = []
    for p in bench.eval_pids:
        for ref in REFS:
            if (p, ref) not in clus:
                continue
            for secs in bench.candidates(p, ref).values():
                for X in secs:
                    for o in ORDERS:
                        k = react_key(p, ref, clus[(p, ref)], X, o)
                        if k not in have:
                            have.add(k)
                            jobs.append((k, p, ref, X, o))

    async def judge(k, p, ref, X, o):
        nonlocal fails
        C = clus[(p, ref)]
        shown = X[::-1] if o == "rev" else X
        sim = "\n".join(f'{chr(65 + i)}. "{t}"' for i, t in enumerate(shown))
        d = await llm(client, sem, JUDGE_SYSTEM, JUDGE_USER.format(desc=bench.desc[p], reactions=show_reactions(C), sim=sim),
                      40 * len(C) + 300, model, kind)
        if d is None:
            fails += 1
            return
        # one simulated comment per reaction and one reaction per simulated comment; only same / partial count
        used_s, used_r, matched = set(), set(), []
        for m in (d.get("matches") if isinstance(d, dict) else d) or []:
            try:
                ri, s_, lv = int(m["reaction_id"]) - 1, m.get("sim_id"), str(m.get("level", "")).lower()
            except (KeyError, TypeError, ValueError):
                continue
            if lv not in ("same", "partial") or not (isinstance(s_, str) and len(s_.strip()) == 1):
                continue
            sx = ord(s_.strip().upper()) - 65
            if 0 <= ri < len(C) and 0 <= sx < len(shown) and sx not in used_s and ri not in used_r:
                used_s.add(sx)
                used_r.add(ri)
                matched.append([ri, lv])
        with (rdir / fname).open("a") as f:
            f.write(json.dumps({"key": k, "matched": matched}) + "\n")
    for i in range(0, len(jobs), 256):
        await asyncio.gather(*(judge(*j) for j in jobs[i:i + 256]))
        print(f"[react] {name} {min(i + 256, len(jobs))}/{len(jobs)} failures={fails}", flush=True)
    await client.close()
    print(f"[react] {name}: calls {len(jobs)}, failures {fails}", flush=True)
