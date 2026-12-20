"""Stimulus bundles of OpenSocial-Bench videos from the dataset (tables/videos.csv + items/*/metadata.json): platform (TikTok / Instagram Reels /
YouTube Shorts), creator display name, caption, posting date, duration, publish time (for the as-of exemplar filter), category.
python scripts/main/prep_bundles.py <dataset dir> <out dir: data/opensocial_bench/bundles>"""
import csv, json, sys
from datetime import datetime, timezone
from pathlib import Path
PLATFORM = {"tiktok": "TikTok", "instagram": "Instagram Reels", "youtube": "YouTube Shorts"}
ds, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); n = 0
for r in csv.DictReader(open(ds / "tables/videos.csv", newline="")):
    m = json.loads((ds / r["item_path"] / "metadata.json").read_text()); a = m.get("author") or {}
    p = ((m.get("source") or {}).get("platform") or "tiktok").lower()
    posted = datetime.fromtimestamp(int(r["publish_time"]), timezone.utc).strftime("%Y-%m-%d") if r["publish_time"] else ""
    st = {"platform": PLATFORM[p], "posted": posted, "duration": int(r["duration_ms"]) / 1000,
          "creator": a.get("nickname") or a.get("full_name") or a.get("name") or a.get("username") or "", "caption": (m.get("video") or {}).get("caption") or "",
          "segments": [], "publish_time": int(r["publish_time"] or 0)}
    json.dump({"stimulus": st, "category": r.get("category") or r.get("subcategory") or "", "item_path": r["item_path"]}, open(out / f"{r['video_id']}.json", "w"), ensure_ascii=False); n += 1
print("bundles", n)
