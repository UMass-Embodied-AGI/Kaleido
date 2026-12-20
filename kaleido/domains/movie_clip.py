"""Video2Reaction: a movie clip is its 16 key frames and the channel's description (no sound, no transcript), on YouTube. watch returns the
key frames inside the asked window (the nearest one when there is none). No search tool: the clips carry no upload date (CondensedMovies was
collected before 2020, so the as-of date is fixed at 2020-01-01) and the task does not need outside knowledge.
env KALEIDO_V2R_WORK: the work dir of tasks/video2reaction/prep.py (frames.json, meta.json, bundles/)."""
import json, os
from pathlib import Path
DROP_TOOLS = {"search"}
WK = Path(os.environ.get("KALEIDO_V2R_WORK") or Path(__file__).resolve().parents[2] / "data/video2reaction/work")
_FR, _MT = {}, {}
def _load():
    if not _FR: _FR.update(json.load(open(WK / "frames.json"))); _MT.update(json.load(open(WK / "meta.json")))
def install(C):
    def meta(v): _load(); return f"Platform: YouTube (a movie clip)\nDescription: {_MT[v]['description']}\nLength: {_MT[v]['duration']:.0f}s"
    def overview(v, max_frames=60, max_audio=4):
        _load(); out = []
        for p, t in _FR[v]: out += [{"type": "text", "text": f"[{C.mmss(t)}]"}, C._img(Path(p))]
        return out
    def clips(v, looks):
        _load(); out = [{"type": "text", "text": "Key frames:"}]; spans = []
        for lk in looks:
            s0, s1 = float(lk["start"]), float(lk["end"])
            fr = [(p, t) for p, t in _FR[v] if s0 <= t <= s1] or [min(_FR[v], key=lambda x: abs(x[1] - (s0 + s1) / 2))]
            for p, t in fr: out += [{"type": "text", "text": f"[{C.mmss(t)}]"}, C._img(Path(p))]
            spans.append(f"{s0:.0f}-{s1:.0f}")
        return out, spans
    def stim(v): _load(); return {"duration": _MT[v]["duration"], "posted": "2020-01-01", "platform": "YouTube"}
    C.meta, C.overview, C.clips, C.stim = meta, overview, clips, stim
    C.transcript = lambda v: "(no transcript)"
