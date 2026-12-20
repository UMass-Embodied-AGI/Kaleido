"""The S1 read-out of a V2R run as sections: the first 100 comments of draws_200.json per clip -> <run>/v2r_draw.jsonl (the writer's input).
python tasks/video2reaction/draws.py <S1 run dir>"""
import json, sys
from pathlib import Path
O = Path(sys.argv[1]); dr = json.load(open(O / "draws_200.json"))
with open(O / "v2r_draw.jsonl", "w") as f:
    for v, cs in dr.items(): f.write(json.dumps({"pid": v, "system": "s1draw", "seed": 0, "comments": [{"text": c} for c in cs[:100]]}, ensure_ascii=True) + "\n")
print("clips", len(dr), "comments/clip", round(sum(min(100, len(x)) for x in dr.values()) / max(1, len(dr)), 1))
