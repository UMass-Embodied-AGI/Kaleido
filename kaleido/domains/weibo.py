"""MF-LLM Weibo: an event is its original post and the first 48 reposts (what every MF-LLM method gets); no frames, sound or transcript.
No watch or search (a text post has nothing to watch; the events are from 2011-2015, before the local Wikipedia dumps, and Reddit / Urban
Dictionary do not cover Weibo). The S1 is Chinese: Chinese key point prompts (kpa_zh) and every reaction asked for as a Chinese noun phrase.
The sampler page is the Weibo repost page (post, the 48 seen reposts with their reposters' profiles); each continuation starts with the profile
of one of the event's later reposters instead of a like tag. A plain repost ("转发微博", no text) is counted and left out of the samples (Weibo's
plain reposts are ~42% of the real ones and identical lines, which the S1 cannot weigh); the counts go to <run>/plain_counts.json and the
plain share is set by tasks/mfllm_weibo/s2.py. env KALEIDO_MF_RUN: the run dir of tasks/mfllm_weibo/prep.py (events.json)."""
import atexit, json, os, re
from pathlib import Path
DROP_TOOLS = {"watch", "search"}
KPA_PROMPTS = "kaleido.domains.weibo_kpa"
REWORD = {"kaleido.s1.page", "kaleido.s1.react_agent", "kaleido.s1.tree_agent", "kaleido.s1.readout", "kaleido.s1.parts", "kaleido.s1.kpa"}
WORDING = [("You watch a short video, write its card", "You read a Weibo post and its first reposts, write its card"), ("the whole video (frames at 1 fps and its sound)", "the whole post"),
           ("a short video", "a Weibo post"), ("A short video", "A Weibo post"), ("videos", "posts"), ("video", "post"), ("Video ", "Post "),
           ("viewers", "reposters"), ("viewer", "reposter"), ("short noun phrase", "short noun phrase written in Chinese (the post and its reposts are Chinese)")]
_E = {}
def EV():
    if not _E: _E.update(json.load(open(Path(os.environ["KALEIDO_MF_RUN"]) / "events.json")))
    return _E
def _seen(v): return "\n".join(f"[{p}] {t}" for p, t in EV()[v]["seen"])
def _post(v): return f"原微博（{EV()[v]['date']}）：{EV()[v]['topic']}\n\n最早的 {len(EV()[v]['seen'])} 条转发（方括号里是转发者的资料）：\n{_seen(v)}"
def install(C):
    def meta(v): return f"Platform: Sina Weibo\nPosted: {EV()[v]['date']}"
    C.meta = meta; C.transcript = lambda v: "(no transcript)"; C.clips = lambda v, looks: ([], [])
    C.overview = lambda v, max_frames=60, max_audio=4: [{"type": "text", "text": _post(v)}]
    C.stim = lambda v: {"duration": 0, "posted": EV()[v]["date"], "platform": "Weibo"}
    C.card_text = lambda v, card, bg=True: meta(v) + "\n" + _post(v)
HEAD = ("新浪微博。一条微博和它下面的转发，按时间先后排列。每条转发前的方括号里是转发者的资料；“转发微博”表示只转发、没写内容，"
        "“//@某人:”后面是被转发的上一层内容。\n\n原微博（{date}）：{topic}\n\n转发：\n")
PLAIN = re.compile(r"^(转发微博|转发|轉發微博|轉發|repost)?[\s。.!！~～]*$", re.I)
COUNTS = {}
def page_head(v, default): return HEAD.format(date=EV()[v]["date"], topic=EV()[v]["topic"]) + "".join(f"[{p}] {t}\n" for p, t in EV()[v]["seen"])
def like_tag(v, r, default): return f"[{r.choice(EV()[v]['later'])}] "
def keep(v, part, tx, default):
    from kaleido.s1 import page as PG
    out = []; c = COUNTS.setdefault(v, {}).setdefault(str(part), [0, 0])
    for x in tx:
        x = re.sub(r"\s+", " ", x or "").strip()
        if x.startswith("[简介") and "]" in x: x = x[x.index("]") + 1:].strip()   # a profile the model wrote itself
        c[1] += 1
        if PLAIN.match(x): c[0] += 1; continue
        x = PG.clean(x)
        if x: out.append(x[:140])
    return out
@atexit.register
def _save_counts():
    if not COUNTS: return
    f = Path(os.environ["KALEIDO_MF_RUN"]) / "plain_counts.json"; old = json.load(open(f)) if f.exists() else {}
    for v, d in COUNTS.items():
        for t, c in d.items(): o = old.setdefault(v, {}).setdefault(t, [0, 0]); o[0] += c[0]; o[1] += c[1]
    json.dump(old, open(f, "w"), indent=0)
