"""WildSCOPE run directory for a split (default full = the 909 threads of the official selection procedure): posts.json, state (the post as
the card, the overview turn the reaction agent expects), minimal bundles, vids.txt. No model call.
python tasks/wildscope/prep.py <run dir> [split full]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import ws_run as W
D = Path(sys.argv[1]); SPLIT = sys.argv[2] if len(sys.argv) > 2 else "full"; (D / "state").mkdir(parents=True, exist_ok=True); (D / "bundles").mkdir(exist_ok=True)
rows = W.load_split(SPLIT); posts = {}
for r in rows:
    f = r["fid"]; posts[f] = {"sub": r["sub"], "post": r["post_text"]}
    json.dump({"turns": [{"role": "user", "pre": "", "media": "overview", "text": "Read the post above. Its comment section will be simulated next."}, {"role": "assistant", "text": "I have read the post."}],
               "card": {"segments": [], "overall": r["post_text"][:600]}}, open(D / "state" / f"{f}.json", "w"), ensure_ascii=False)
    json.dump({"vid": f, "category": "reddit", "stimulus": {"platform": "Reddit", "creator": None, "caption": r["post_text"][:300], "posted": "2019-01-01", "duration": 0, "segments": []}}, open(D / "bundles" / f"{f}.json", "w"))
json.dump(posts, open(D / "posts.json", "w"), ensure_ascii=False); (D / "vids.txt").write_text(",".join(posts)); (D / "split.txt").write_text(SPLIT); print("split", SPLIT, "threads", len(posts))
