"""S1 first reaction list: one instruction-model agent after the card steps. The conversation continues from the card request and the
finished card; the model calls watch (<= 10 s at 1 fps + sound), search (Wikipedia, Urban Dictionary, Reddit, as of the posting date),
set_background, add_reactions, remove_reactions and finish, in any order and as often as it wants, and ends the run itself. First turn with
thinking. The program only: refuses near-duplicates (word Jaccard >= .6) and more than 4 items in one pattern, answers the first two finish
calls with a review request (inside the video, then outside it), caps lookups before a first list at 8, caps the run at 30 turns. No count
anywhere in the prompt. Needs tool-calling servers (scripts/serve.sh role *_tool). Only the list is used downstream.
python -m kaleido.s1.react_agent --state <run>/state --out <run>/agent --urls <url spec> --vids <file | a,b> [--conc 64]
out: <out>/trace/<v>.json (a trace that ended in an error is redone on a restart), <out>/reactions.json ([name, share] + the general bucket
with the agent's share g), <out>/background.json"""
import os, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, random, re, traceback
from kaleido.s1.agent import Agent, Pool, Tool, run, urls
from kaleido.s1.common import clips, overview, stim
from kaleido.s1 import tools as TL
GEN = "general reactions with no specific focus (pure emoji, laughter, tagging friends, vague praise)"; STATE = None
SYSTEM = """You watch a short video, write its card, and then work out what its viewers will talk about in the comment section, before any comment exists.
You have tools. You decide what to do, in what order, how much, and when you are done."""
TASK = """Your card is finished. Now produce two things.
1. Background: outside knowledge a viewer would bring to this video and the card does not explain (a real person, a show and its contestants, a film, game or character, a team or event, a song or sound, a meme, slang, a product launch, a place, an earlier controversy). Use only what your lookups found, not your memory. Most videos need little or nothing; an empty background is fine. World-famous brands and generic hashtags do not count.
2. Reactions: what the comments will be ABOUT, each as a short noun phrase: a person, an animal, an object, an action, a moment, a line, a place, an event, one aspect of the video (its editing, its music, its premise, whether it is real or staged), or an outside thing viewers bring up (a famous person, a show, a brand, a meme, a situation from their own lives). Not how people feel or what they claim (not "praise", "jokes", "disbelief"). Qualities of the same thing are ONE reaction. Each must be a concrete thing you could point to in this video or a concrete outside reference, never a broad category. Do not list things nobody would write a comment about, and do not list hashtags.
The reaction list is final: later, simulated comments are sorted into it and nothing can be added then, so whatever real viewers would single out must be on it.
Look at any part of the video again, and look things up, as much as you need. You can change the background and add to or remove from the list as often as you like. Call finish when more work would not change them."""
PARAM = lambda props, req: {"type": "object", "properties": props, "required": req}
def nparts(parts, kind): return sum(p["type"] == kind for p in parts)
async def watch(a, c):
    s0, s1 = float(a["start"]), float(a["end"]); s1 = min(s1, s0 + 10); parts, spans = clips(c["v"], [{"start": s0, "end": s1}])
    if not spans: return f"Nothing to watch in {s0}-{s1} s. The video lasts {c['dur']:.0f} s.", False
    im = nparts(parts, "image_url"); au = nparts(parts, "input_audio")
    if c["images"] + im > 150 or c.get("tok_in", 0) > 50000: return "No more room for frames in this conversation. Work with what you have.", False
    note = ""
    if c["audios"] + au > 8: parts = [p for p in parts if p["type"] != "input_audio"]; au = 0; note = " No more room for sound, frames only."
    c["images"] += im; c["audios"] += au; c["watched"].append([s0, s1])
    return [{"type": "text", "text": f"Seconds {spans[0]}, every frame at 1 fps{', then the sound' if au else ''}.{note} Your card is finished, do not write it again. Use what you see to change your reactions."}] + parts[1:], False
async def search(a, c):
    src, q = str(a.get("source", "")), str(a.get("query", "")).strip()
    if src == "wikipedia": k = {"source": src, "title": q}
    elif src == "urbandictionary": k = {"source": src, "q": q}
    elif src == "reddit": k = {"source": src, "subreddit": str(a.get("subreddit", "")).strip().removeprefix("r/"), "keywords": q.lower().split()}
    else: return "source must be wikipedia, urbandictionary or reddit.", False
    c["searches"] += 1
    if c["searches"] > 8 and not c["list"]: return "You have looked up enough for now. Add your reactions with add_reactions before looking up anything else.", False
    key = (src, q.lower(), str(a.get("subreddit", "")).lower())
    if key in c["asked"]: return "You already looked this up, the result is above. Do not repeat a lookup.", False
    x = await asyncio.to_thread(TL.lookup, k, c["posted"]); c["asked"][key] = bool(x); return (x[:1500] if x else f"No result for {q} in {src} before {c['posted']}."), False
async def set_bg(a, c):
    xs = a.get("items"); xs = xs if isinstance(xs, list) else []; c["background"] = [{"item": str(x.get("item", "")).strip(), "explain": str(x.get("explain", "")).strip()} for x in xs if isinstance(x, dict) and str(x.get("item", "")).strip()]
    return f"Background saved: {len(c['background'])} items.", False
STOP = {"the", "a", "an", "of", "this", "that", "their", "its"}
def words(n): return [w for w in re.findall(r"[\w']+", n.lower()) if w not in STOP]
def near(n, ys):
    A = set(words(n))
    for y in ys:
        B = set(words(y))
        if A and B and len(A & B) / len(A | B) >= .6: return y
    return None
def keys(n):
    """pattern keys of a name: its first word when it has at least 2 words, its last two words when it has at least 4"""
    w = words(n); out = []
    if len(w) >= 2: out.append("^" + w[0])
    if len(w) >= 4: out.append(" ".join(w[-2:]) + "$")
    return out
async def add(a, c):
    items = a.get("items")
    if not isinstance(items, list) or not items: return "items must be a non-empty list of reaction names.", False
    names = [str(x.get("name", "") if isinstance(x, dict) else x).strip() for x in items]; names = [n for n in names if n]; added = []; dup = []; tmpl = []; over = 0
    heads = {}
    for y in c["list"]:
        for k in keys(y): heads[k] = heads.get(k, 0) + 1
    for n in names:
        if len(added) >= 15 or len(c["list"]) >= 60: over += 1; continue
        y = near(n, c["list"])
        if y is not None: dup.append(n); continue
        if any(heads.get(k, 0) >= 4 for k in keys(n)): tmpl.append(n); continue
        c["list"][n] = 0.; added.append(n)
        for k in keys(n): heads[k] = heads.get(k, 0) + 1
    c["empty_adds"] = 0 if added else c["empty_adds"] + 1
    c["versions"].append(list(c["list"])); c["dropped"] += len(dup) + len(tmpl) + over
    msg = f"Added {len(added)}. The list now has {len(c['list'])} reactions."
    if dup: msg += f" Not added, nearly the same as one already listed: {'; '.join(dup[:6])}."
    if tmpl: msg += f" Not added, too many in the same pattern: {'; '.join(tmpl[:6])}."
    if over: msg += f" {over} more were not read: at most 15 per call and 60 in all."
    if dup or tmpl or over: msg += " Do not resend them; add only things that are really different."
    if c["empty_adds"] >= 2: msg += " Nothing new has been accepted twice in a row: your list is complete, call finish."
    return msg, False
async def remove(a, c):
    items = a.get("items"); items = items if isinstance(items, list) else [items]; gone = []
    for x in items:
        k = next((y for y in c["list"] if y.lower() == str(x).strip().lower()), None)
        if k: del c["list"][k]; gone.append(k)
    c["versions"].append(list(c["list"])); return f"Removed {len(gone)}. The list now has {len(c['list'])} reactions.", False
REVIEW = ["""Before finishing, go through the video again from start to end. For each moment, action, spoken line, on-screen text and person, ask whether some viewers would comment on it and it is not on your list yet. Small threads count: a thing only a few viewers mention still belongs on the list. Use watch where you need to see a part again. Add them with add_reactions, then call finish.""",
"""Now think outside the video. What would viewers of this particular video bring up that it does not show: a famous person, a show, a film, a game, a brand, a product or a meme it reminds them of, or an experience of their own that it makes them tell? Use search if you need to. Add only what real viewers of this video would really bring up, each as a concrete thing, not a category and not something about the creator's private life. Add them with add_reactions, then call finish."""]
async def finish(a, c):
    if not c["list"]: return "The reaction list is empty. Add reactions with add_reactions first.", False
    if c["reviews"] < len(REVIEW): c["reviews"] += 1; c["sizes"].append(len(c["list"])); return REVIEW[c["reviews"] - 1], False
    try: g = float(a["general_share"])
    except Exception: return "general_share must be a number from 0 to 100.", False
    if not 0 <= g <= 100: return "general_share must be a number from 0 to 100.", False
    c["g"] = g if g <= 1 else g / 100; c["why"] = str(a.get("reason", "")); return "Done.", True
TOOLS = [
    Tool("watch", "Look closely at one part of the video: every frame at 1 fps and its sound, at most 10 seconds per call.", PARAM({"start": {"type": "number", "description": "start second"}, "end": {"type": "number", "description": "end second"}}, ["start", "end"]), watch),
    Tool("search", "Look up outside knowledge as it stood before the video was posted. source: wikipedia (query = article title), urbandictionary (query = term), reddit (subreddit + query = keywords, the 14 days before posting).", PARAM({"source": {"type": "string", "enum": ["wikipedia", "urbandictionary", "reddit"]}, "query": {"type": "string"}, "subreddit": {"type": "string"}}, ["source", "query"]), search),
    Tool("set_background", "Save the whole background, replacing the previous one.", PARAM({"items": {"type": "array", "items": {"type": "object", "properties": {"item": {"type": "string"}, "explain": {"type": "string", "description": "what it is and how it connects to this video, 1-2 sentences"}}, "required": ["item", "explain"]}}}, ["items"]), set_bg),
    Tool("add_reactions", "Add reactions to your list, at most 15 per call. Send only new ones, not the whole list.", PARAM({"items": {"type": "array", "items": {"type": "string", "description": "short noun phrase"}}}, ["items"]), add),
    Tool("remove_reactions", "Remove reactions from your list.", PARAM({"items": {"type": "array", "items": {"type": "string"}}}, ["items"]), remove),
    Tool("finish", "End the work. The current background and reaction list are final.", PARAM({"general_share": {"type": "number", "description": "percent of all comments about nothing specific (pure emoji, laughter, tagging friends, vague praise)"}, "reason": {"type": "string", "description": "why more work would not change the result"}}, ["general_share", "reason"]), finish)]
from kaleido import domain as DM
TOOLS = DM.tools(TOOLS)   # the domain's tools (reddit: no watch; movie_clip: no search; weibo: neither)
AG = Agent(system=SYSTEM, tools=TOOLS, max_turns=30, max_tokens=2500, think_first=True, force_after_text=True, nudge="Your card is finished, do not write it again. Continue with the tools: change your reactions with add_reactions or remove_reactions, or call finish when you are done.")
def prior(v):
    s = json.load(open(STATE / f"{v}.json")); t = s["turns"][0]; assert t.get("media") == "overview"; card = {k: x for k, x in s["card"].items() if k != "background"}
    parts = overview(v); pre = [{"type": "text", "text": t.get("pre", "")}] if t.get("pre") else []
    return [{"role": "user", "content": pre + parts + [{"type": "text", "text": t["text"]}]}, {"role": "assistant", "content": json.dumps(card, ensure_ascii=False)}], nparts(parts, "image_url"), nparts(parts, "input_audio")
async def one(v, pool, O, sem):
    f = O / "trace" / f"{v}.json"
    if f.exists() and json.load(open(f)).get("ended") != "error": return json.load(open(f))   # a run that ended in an error (servers gone) is redone
    async with sem:
        st = stim(v); pr, im, au = prior(v); c = {"v": v, "dur": float(st["duration"]), "posted": st["posted"], "list": {}, "background": [], "watched": [], "g": None, "why": "", "versions": [], "images": im, "audios": au, "reviews": 0, "sizes": [], "long": 0, "dropped": 0, "asked": {}, "empty_adds": 0, "searches": 0}
        try: t = await run(AG, pool, TASK, c, prior=pr)
        except Exception as e: t = {"turns": [], "ended": "error", "seconds": 0, "error": traceback.format_exc()[-800:]}; print("FAILED", v, str(e)[:200], flush=True)
    t.update(vid=v, duration=c["dur"], reactions=[[k, e] for k, e in c["list"].items()], background=c["background"], g=c["g"], why=c["why"], watched=c["watched"], versions=c["versions"], sizes=c["sizes"] + [len(c["list"])], long=c["long"], dropped=c["dropped"]); json.dump(t, open(f, "w"), ensure_ascii=False, indent=1)
    names = [k["name"] for x in t["turns"] for k in x["calls"]]; print(v, f"turns {len(t['turns'])} watch {names.count('watch')} search {names.count('search')} bg {names.count('set_background')} saves {names.count('set_reactions')} ended {t['ended']} reactions {len(c['list'])} background {len(c['background'])} {t['seconds']}s", flush=True); return t
async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--out", required=True); ap.add_argument("--urls", required=True); ap.add_argument("--vids", required=True); ap.add_argument("--conc", type=int, default=20); A = ap.parse_args(); global STATE; STATE = Path(A.state)
    O = Path(A.out); (O / "trace").mkdir(parents=True, exist_ok=True); V = (open(A.vids).read().strip() if os.path.isfile(A.vids) else A.vids).split(",")   # os.path.isfile: a long csv is not a path (Path.exists raises ENAMETOOLONG)
    pool = Pool(A.urls); sem = asyncio.Semaphore(A.conc); res = await asyncio.gather(*(one(v, pool, O, sem) for v in V)); out = {}
    for t in res:
        g = t["g"] if t["g"] is not None else .15; n = len(t["reactions"]); out[t["vid"]] = [[k, (1 - g) / max(1, n)] for k, _ in t["reactions"]] + [[GEN, g]]
    json.dump(out, open(O / "reactions.json", "w"), ensure_ascii=False, indent=1); json.dump({t["vid"]: t["background"] for t in res}, open(O / "background.json", "w"), ensure_ascii=False, indent=1); print("DONE", len(out), flush=True)
if __name__ == "__main__": asyncio.run(main())
