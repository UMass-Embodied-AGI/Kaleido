"""MF-LLM Weibo run directory (no model call). Same events and agents as MF-LLM's run_mf_batch.py:
the 20 "Existing" test events of run_mf_batch.py, first 300 reposts by time, agents 1-48 seen (copied), 49.. simulated.
Writes <out>/events.json {name: {mid, cls, file, date, topic, seen: [[profile, text]], later: [profile], n}}, state/<name>.json (post as card), bundles/<name>.json, vids.txt.
python tasks/mfllm_weibo/prep.py <run dir>   (events from data/mfllm_weibo/events/<mid>.json)"""
import datetime, json, os, re, sys
from pathlib import Path
EVENTS = {"sewage": ("3533780360431082", "News"), "weibo": ("3472189711824480", "News"), "traffic": ("3455278454240838", "News"), "fund": ("3437038370353137", "News"),
          "bank": ("13347733575", "News"), "towing": ("3910494551004498", "News"), "liuxiang": ("3476720403686044", "Sports"), "hengda": ("3911688812086927", "Sports"),
          "football": ("3917810986061517", "Sports"), "retirement": ("3454256721550776", "Politics"), "property": ("3479678805595388", "Politics"), "wage": ("3918809943738630", "Politics"),
          "phone": ("3476379494883694", "Technology"), "water": ("3466379833885944", "Health"), "durian": ("3607987484215361", "Health"), "attack": ("3909189702979876", "Crime"),
          "kangxi": ("3464863219571406", "Culture"), "conspiracy": ("3463394076393322", "Culture"), "lobster": ("3466544342618479", "Culture"), "houge": ("3555198087457574", "Culture")}
NMAX, SEEN = 300, 48
def prof(a):
    """the profile fields of their build_state (description, friends / followers level)"""
    fo = a.get("followers_count") or 0; fr = a.get("friends_count") or 0
    il = "非常小" if fo < 100 else "较小" if fo <= 500 else "适中" if fo <= 1000 else "较大" if fo <= 10000 else "非常大"
    fl = "非常少" if fr < 10 else "较少" if fr <= 30 else "适中" if fr <= 1000 else "较多" if fr <= 3000 else "非常多"
    desc = re.sub(r"\s+", " ", str(a.get("user_description") or "")).strip()[:30] or "无"
    return f"简介：{desc}｜关注{fl}｜影响力{il}"
if __name__ == "__main__":
    O = Path(sys.argv[1]); DATA = Path(os.environ.get("KALEIDO_MF_DATA") or Path(__file__).resolve().parents[2] / "data/mfllm_weibo") / "events"; (O / "state").mkdir(parents=True, exist_ok=True); (O / "bundles").mkdir(exist_ok=True); EV = {}
    for name, (mid, cls) in EVENTS.items():
        f = DATA / f"{mid}.json"; d = json.load(open(f)); tw = sorted(d[1:], key=lambda x: x.get("t", 0))[:NMAX]
        date = datetime.datetime.fromtimestamp(int(d[0]["t"])).strftime("%Y-%m-%d"); topic = d[0]["text"]
        EV[name] = {"mid": mid, "cls": cls, "file": str(f), "date": date, "topic": topic, "n": len(tw),
                    "seen": [[prof(x), re.sub(r"\s+", " ", x["text"]).strip()[:140] or "转发微博"] for x in tw[:SEEN]], "later": [prof(x) for x in tw[SEEN:]] or [prof(x) for x in tw]}
        json.dump({"turns": [{"role": "user", "pre": "", "media": "overview", "text": "Read the Weibo post and its first reposts above. Its later reposts will be simulated next."}, {"role": "assistant", "text": "I have read the post."}],
                   "card": {"segments": [], "overall": topic[:600]}}, open(O / "state" / f"{name}.json", "w"), ensure_ascii=False)
        json.dump({"vid": name, "category": "weibo", "stimulus": {"platform": "Weibo", "creator": None, "caption": topic[:300], "posted": date, "duration": 0, "segments": []}, "voice_db": {}}, open(O / "bundles" / f"{name}.json", "w"), ensure_ascii=False)
    json.dump(EV, open(O / "events.json", "w"), ensure_ascii=False, indent=0); (O / "vids.txt").write_text(",".join(EV)); print("events", len(EV), "simulated agents", sum(max(0, e["n"] - SEEN) for e in EV.values()))
