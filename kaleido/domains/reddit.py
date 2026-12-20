"""WildSCOPE: a Reddit thread's post is the stimulus and the card (no frames, sound or transcript). No watch tool (a post has nothing to
watch); search stays, as of 2019-01-01 (the threads are from 2019, the day is not in the data). The prompts say post / commenter instead of
video / viewer. env KALEIDO_WS_RUN: the run dir of tasks/wildscope/prep.py (posts.json {fid: {sub, post}})."""
import json, os
from pathlib import Path
DROP_TOOLS = {"watch"}
REWORD = {"kaleido.s1.page", "kaleido.s1.kpa_prompts", "kaleido.s1.react_agent", "kaleido.s1.tree_agent", "kaleido.s1.readout", "kaleido.s1.parts", "kaleido.s1.kpa"}
WORDING = [("You watch a short video, write its card", "You read a Reddit post, write its card"), ("the whole video (frames at 1 fps and its sound)", "the whole post"),
           ("a short video", "a Reddit post"), ("A short video", "A Reddit post"), ("videos", "posts"), ("video", "post"), ("Video ", "Post "),
           ("viewers", "commenters"), ("viewer", "commenter")]
_P = {}
def _post(v):
    if not _P: _P.update(json.load(open(Path(os.environ["KALEIDO_WS_RUN"]) / "posts.json")))
    t, _, b = _P[v]["post"].partition("  "); return f"Title: {t.strip()}\nPost: {b.strip()}"[:6000]
def install(C):
    def meta(v): _post(v); return f"Platform: Reddit (r/{_P[v]['sub']})"
    C.meta = meta; C.transcript = lambda v: "(no transcript)"; C.clips = lambda v, looks: ([], [])
    C.overview = lambda v, max_frames=60, max_audio=4: [{"type": "text", "text": _post(v)}]
    C.stim = lambda v: {"duration": 0, "posted": "2019-01-01", "platform": "Reddit"}
    C.card_text = lambda v, card, bg=True: meta(v) + "\n" + _post(v)
