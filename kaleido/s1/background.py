"""Background of the card: outside knowledge a viewer brings that the card does not explain. Text only, instruction model, on the finished
card: (1) list the specific outside references the video takes for granted (people, shows and contestants, characters, teams or events, songs,
memes, slang, products, places), each with where it shows up and its full official name; an empty list is the expected answer for most videos;
(2) every reference is looked up by its own name automatically (Wikipedia, fuzzy title; Urban Dictionary for slang, memes and phrases or when
Wikipedia has nothing), the model adds up to 2 Reddit lookups, all as of the posting day (kaleido/s1/tools.py); (3) background items are written
ONLY from the lookup results (no hit -> no item; at most 4), and a result whose meaning does not fit how the video uses the term is dropped.
Items go to card["background"] (shown on the sampler page by card_text); the steps go to "background_step".
python -m kaleido.s1.background --state-in <card dir> --state-out <dir> --lm <url spec> --vids a,b"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, asyncio, json, re, shutil
from kaleido.s1.common import Chat, card_text, stim, transcript
from kaleido.s1 import tools as TL
ap = argparse.ArgumentParser(); ap.add_argument("--state-in", required=True); ap.add_argument("--state-out", required=True); ap.add_argument("--lm", required=True)
ap.add_argument("--vids", default=""); A = ap.parse_args()
SI, SO = Path(A.state_in), Path(A.state_out); SO.mkdir(parents=True, exist_ok=True)
vids = A.vids.split(",") if A.vids else sorted(p.stem for p in SI.glob("*.json"))
DECIDE = """{card}

Transcript (Whisper, may contain errors):
{tr}

Does understanding this video depend on OUTSIDE knowledge that the card above does not explain? Only count SPECIFIC references the video takes for granted: a real person or creator, a TV show and its contestants, a film, game or character, a team, match or event, a song or sound, a meme or trend, a slang word or phrase, a product launch, a place or institution, an earlier controversy.
Do NOT count: anything the video itself shows or explains; general topics (a gym vlog, crop tops, a luxury car, a construction method); world-famous brands, platforms or products everyone knows (TikTok, Instagram, Netflix, PlayStation, Nike, iPhone, McDonald's); generic hashtags (#fyp, #viral, #ootd, #funny); common knowledge.
Most videos need nothing; then return empty lists.
For each reference (at most 5), give its name as written or said in the video, its FULL OFFICIAL name (the title a Wikipedia article or dictionary entry would have, e.g. #loveislandusa -> Love Island USA, "bac" -> Baccalauréat, "Australia vs Egypt" -> Australia national soccer team; for slang, the phrase itself), its kind, and where it appears (quote the caption, on-screen text or line). Each will be looked up by its official name, then by the name as written, in Wikipedia or Urban Dictionary, as of the posting date {date}.
You may also add up to 2 Reddit lookups when a community was discussing it right before posting:
  {{"subreddit": "<subreddit name>", "keywords": ["<2-4 specific lowercase keywords: names, terms>"]}}
Return JSON {{"references": [{{"name": "<as written>", "official": "<full official name>", "kind": "person|show|film|game|character|team|event|song|meme|slang|product|place|other", "where": "..."}}, ...], "reddit": [...]}}. ONLY the JSON."""
WRITE = """{card}

You looked up outside references of this video. The results:
{results}

Write the background a viewer would bring to this video, using ONLY facts stated in the results above (nothing from your own memory). One item per reference that a result explains, at most 4 items. Leave out a reference whose lookup found nothing, found something else with the same name, or gives a meaning that does not fit how the video uses the term (check it against the caption, text or line). Leave out world-famous brands and platforms. Each item: what it is, and how it connects to this video, in 1-2 sentences.
Return JSON {{"background": [{{"item": "<name or term>", "explain": "...", "source": "wikipedia | urbandictionary | reddit"}}, ...]}} (an empty list if no result helps). ONLY the JSON."""
SRC = ("wikipedia", "urbandictionary", "reddit")
GEO = re.compile(r"\bis an? (landlocked |sovereign |transcontinental |island |coastal )*(country|nation|city|capital|metropolis|state|province)\b|\bis the (capital|largest city)\b", re.I)   # v3 check (10-31)
async def one(lm, v):
    st = json.load(open(SI / f"{v}.json")); card = st["card"]; posted = stim(v)["posted"]; ct = card_text(v, card, bg=False)
    j = await lm.json([{"role": "user", "content": DECIDE.format(card=ct, tr=transcript(v)[:6000], date=posted)}], ("references", "reddit"), max_tokens=1500, temperature=.3, need=())
    refs = [r for r in (j.get("references") or []) if isinstance(r, dict) and str(r.get("name", "")).strip()][:5]; res = []
    async def look(q):
        try: return await asyncio.to_thread(TL.lookup, q, posted)
        except Exception as e: print("TOOLERR", q, str(e)[:100], flush=True); return None
    for r in refs:   # by its own name: Wikipedia first (slang / memes / phrases: Urban Dictionary first), the other one when the first finds nothing
        names = list(dict.fromkeys(n for n in (str(r.get("official") or "").strip(), str(r["name"]).strip().lstrip("#@")) if n))
        order = ["urbandictionary", "wikipedia"] if r.get("kind") in ("slang", "meme") else ["wikipedia", "urbandictionary"]; hit = False
        for name in names:   # official name first, then as written; per name the source order above
            for src in order:
                q = {"source": src, "title": name} if src == "wikipedia" else {"source": src, "q": name}; x = await look(q); res.append({"q": q, "result": x})
                if x: hit = True; break
            if hit: break
    for rd in [x for x in (j.get("reddit") or []) if isinstance(x, dict) and x.get("subreddit")][:2]:
        q = {"source": "reddit", "subreddit": rd["subreddit"], "keywords": rd.get("keywords") or []}; res.append({"q": q, "result": await look(q)})
    qs = [x["q"] for x in res]
    bg = []
    if any(x["result"] for x in res):
        txt = "\n\n".join(f'Lookup {x["q"]}: {x["result"][:1500]}' for x in res if x["result"])
        hit_text = {}
        for x in res:
            if x["result"] and x["q"].get("source") == "wikipedia":
                m = re.match(r"Wikipedia \(\d+ dump\) (.*?): (.*)", x["result"], re.S)
                if m: hit_text[m.group(1).lower()] = m.group(2)[:400]; hit_text[str(x["q"].get("title", "")).lower()] = m.group(2)[:400]
        w = await lm.json([{"role": "user", "content": WRITE.format(card=ct, results=txt)}], ("background",), max_tokens=1500, temperature=.3, need=())
        bg = [x for x in (w.get("background") or []) if isinstance(x, dict) and x.get("item") and x.get("source") in SRC][:4]
        bg = [x for x in bg if not GEO.search(hit_text.get(str(x["item"]).lower(), ""))]   # check: a country or city article is common knowledge
    card = dict(card); card["background"] = bg; st["card"] = card
    if st.get("turns"): st["turns"][-1]["text"] = json.dumps(card, ensure_ascii=False)   # the card turn's reply = the card with its background (orch.py plan reads it)
    st["background_step"] = {"version": "v3", "references": refs, "lookups": res}
    json.dump(st, open(SO / f"{v}.json", "w"), ensure_ascii=False, indent=1)
    return v, f"refs {len(refs)} lookups {len(qs)} hits {sum(bool(x['result']) for x in res)} background {len(bg)}"
async def main():
    lm = Chat(A.lm); out = await asyncio.gather(*(one(lm, v) for v in vids))
    for v, s in out: print(v, s, flush=True)
    print("background calls", dict(lm.st), flush=True)
asyncio.run(main())
