"""The bench view of the dataset: view/items/<dt>/<cat>/<vid>/ = per-video dirs whose files link into the dataset, except metadata.json (publish_time as
epoch seconds), view/tables/videos.jsonl, view/tables/comments.jsonl (top-level only, re-ranked by likes), and view/split.json
(every video in dev; the floor negatives are drawn from the same videos).
  python -m opensocial_bench.make_view data/opensocial_bench data/opensocial_bench/bench_view
"""
import collections, json, os, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path

ds, view = Path(sys.argv[1]).absolute(), Path(sys.argv[2])   # not resolved: item links go through the repo's data/ link
assert not view.exists(), f"{view} exists"
(view / "tables").mkdir(parents=True)


def epoch(v):
    if isinstance(v, (int, float)) or v is None:
        return v
    try:
        return int(datetime.fromisoformat(str(v).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
    except ValueError:
        return None


records, by = [], collections.defaultdict(list)
db = sqlite3.connect(ds / "dataset.sqlite")
for vid, mj in db.execute("select video_id, metadata_json from videos"):
    m = json.loads(mj)
    m["video_id"] = vid
    m.setdefault("source", {})["video_id"] = vid
    m.setdefault("video", {})["publish_time"] = epoch(m["video"].get("publish_time"))
    src_dir, dst_dir = (ds / m["asset"]["path"]).parent, (view / m["asset"]["path"]).parent
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.name != "metadata.json" and not (dst_dir / f.name).exists():
            os.symlink(f, dst_dir / f.name)
    item = json.loads((src_dir / "metadata.json").read_text())
    item.setdefault("video", {})["publish_time"] = epoch(item["video"].get("publish_time"))
    (dst_dir / "metadata.json").write_text(json.dumps(item, ensure_ascii=False, indent=2))
    records.append(m)
for vid, cid, text, ct, dg, rc in db.execute(
        "select video_id, comment_id, text, create_time, digg_count, reply_count from comments where comment_level = 0"):
    by[vid].append({"video_id": vid, "comment_id": cid, "text": text, "create_time": ct, "digg_count": dg or 0, "reply_count": rc or 0})
records.sort(key=lambda m: (m["source"]["discourse_type"], m["source"]["category"], m["video_id"]))
vids = [m["video_id"] for m in records]
with open(view / "tables/videos.jsonl", "w") as f:
    for m in records:
        f.write(json.dumps(m, ensure_ascii=False) + "\n")
with open(view / "tables/comments.jsonl", "w") as f:
    for vid in vids:
        cs = sorted(by.get(vid, []), key=lambda c: (-c["digg_count"], c["create_time"] or 0, c["comment_id"]))
        for r, c in enumerate(cs, 1):
            f.write(json.dumps(dict(c, rank=r), ensure_ascii=False) + "\n")
cat_n = collections.Counter(m["source"]["category"] for m in records)
assert min(cat_n.values()) >= 2, "a category with one video has no same-category floor negative"
(view / "split.json").write_text(json.dumps({"corpus": ds.name, "rule": "every video of the dataset is dev", "dev": vids, "holdout": []}))
print(f"{len(vids)} videos -> {view} | platforms {dict(collections.Counter(m['source'].get('platform') for m in records))}")
