"""Video2Reaction work dir from the released data (GETTING_STARTED.md): per clip 16 key frames (scene middles, evenly thinned), the channel's
description, duration and the label distribution; all 2,070 test clips and 100 validation clips. Test order = a seed-0 shuffle, so
vids_test100.txt is the 100-clip subset of the earlier rows.
python tasks/video2reaction/prep.py [data/video2reaction]   reads <dir>/hf/{test,val}.json and <dir>/key_frames/<clip>/index.csv + jpgs, writes <dir>/work/"""
import csv, json, random, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "data/video2reaction").resolve(); KF, WK = D / "key_frames", D / "work"
WK.mkdir(parents=True, exist_ok=True)
def secs(t): h, m, s = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)
frames, meta, labels, vids, miss = {}, {}, {}, {}, []
for split, n in (("test", None), ("val", 100)):
    J = json.load(open(D / "hf" / f"{split}.json")); ids = sorted(J); random.Random(0).shuffle(ids); ids = ids[:n] if n else ids; vids[split] = []
    for v in ids:
        if not (KF / v / "index.csv").exists(): miss.append(v); continue
        rows = list(csv.DictReader(open(KF / v / "index.csv")))
        fs = [(KF / v / f"{int(r['scene_number']) + 1:03d}.jpg", (secs(r["start_time"]) + secs(r["end_time"])) / 2) for r in rows]
        fs = [(str(p), t) for p, t in fs if p.exists()]
        if not fs: miss.append(v); continue
        if len(fs) > 16: fs = [fs[i] for i in np.linspace(0, len(fs) - 1, 16, dtype=int)]
        x = J[v]; frames[v] = fs; meta[v] = {"split": split, "description": x["clip_description"], "duration": secs(rows[-1]["end_time"])}
        labels[v] = x["reaction_outcome"]["reaction_distribution"]; vids[split].append(v)
T = vids["test"]
for name, ids in (("vids_test.txt", T), ("vids_test100.txt", T[:100]), ("vids_val.txt", vids["val"])): (WK / name).write_text(",".join(ids))
json.dump(frames, open(WK / "frames.json", "w"), indent=0); json.dump(meta, open(WK / "meta.json", "w"), indent=1); json.dump(labels, open(WK / "labels.json", "w"))
(WK / "bundles").mkdir(exist_ok=True)
for v, m in meta.items():
    st = {"platform": "YouTube", "creator": None, "caption": m["description"], "posted": "2020-01-01", "duration": m["duration"],
          "segments": [{"text": f"[0-{m['duration']:.0f}s] {m['description']}", "t_start": 0.0, "t_end": m["duration"], "len": m["duration"]}]}
    json.dump({"vid": v, "category": "movie-clips", "stimulus": st}, open(WK / "bundles" / f"{v}.json", "w"))
print("test", len(T), "val", len(vids["val"]), "missing", len(miss), "frames/clip", round(float(np.mean([len(x) for x in frames.values()])), 2))
