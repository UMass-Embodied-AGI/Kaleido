"""Model inputs of OpenSocial-Bench videos from the dataset items: <out>/<vid>/frames/%05d.jpg (2 fps, frame i at i / 2 s), audio.wav (16 kHz mono;
silence for a video without sound) and asr.json (the item's Whisper transcript). Needs ffmpeg on PATH. Skips videos that are done.
python scripts/main/prep_media.py <dataset dir (items/<type>/<category>/<vid>/)> <out dir: data/opensocial_bench/video_pre> [vids csv | file] [--jobs 16]"""
import json, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
args = [a for a in sys.argv[1:] if not a.startswith("--")]; J = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 16
DS, OUT = Path(args[0]), Path(args[1]); items = {p.name: p for p in DS.glob("items/*/*/*") if (p / "video.mp4").exists()}
vids = (open(args[2]).read().strip() if len(args) > 2 and Path(args[2]).is_file() else args[2]).split(",") if len(args) > 2 else sorted(items)
def one(v):
    d, s = OUT / v, items[v]; f = d / "frames"
    if (d / "asr.json").exists() and (d / "audio.wav").exists() and any(f.glob("*.jpg")): return v, "done"
    f.mkdir(parents=True, exist_ok=True); asr = json.load(open(s / "asr.json")); dur = float(asr.get("duration") or 0)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(s / "video.mp4"), "-vf", "fps=2", "-q:v", "2", str(f / "%05d.jpg")], check=True)
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(s / "video.mp4"), "-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(d / "audio.wav")])
    if r.returncode != 0 or not (d / "audio.wav").exists():   # no audio stream
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", f"{max(dur, 1):.2f}", "-sample_fmt", "s16", str(d / "audio.wav")], check=True)
    shutil.copy(s / "asr.json", d / "asr.json"); n = len(list(f.glob("*.jpg")))
    return v, f"frames {n} (asr says {asr.get('n_frames')})"
with ThreadPoolExecutor(J) as ex:
    res = list(ex.map(one, [v for v in vids if v in items]))
bad = [(v, m) for v, m in res if "frames" in m and m.split()[1] != m.split()[-1].rstrip(")")]
print("videos", len(res), "missing items", len([v for v in vids if v not in items]), "frame-count mismatches", len(bad), bad[:3])
