"""OpenSocial-Bench video-linked metrics: is a simulated section tied to *this* video the way the video's real comments are?

Borrowed from text-to-image evaluation (comment = text, video = image), with one frozen encoder and no training:
CLIP ViT-B/32 (openai/clip-vit-base-patch32, the CLIPScore encoder).
  video    FRAMES uniform frames over the whole clip (the two endpoints dropped). Each frame is padded to a square with
           CLIP's mean colour and is not cropped, so the whole 9:16 frame is kept. Embed each frame with CLIP's image
           encoder, L2-normalise, take the mean, and normalise again. OpenCV decodes; when it gets fewer than FRAMES
           frames (it fails silently on AV1), PyAV (libdav1d) seeks to the same timestamps.
  comment  CLIP text embedding (77-token limit); exact duplicates inside a section count once.

Real comments are noisy and are not captions, so neither score is "higher is better". Like ED, each one compares the
section with a real reference half of the same video; @ceiling (the other real half) is the noise floor.
  rprec_w1 ↓      R-precision profile (Xu et al. 2018, AttnGAN). Candidates = the target + N_DIS videos drawn from the
                  pool videos of the target's category (the dataset, any platform). There are N_DRAW draws per video, seeded
                  by SEED and the video id, so a subset of videos gets the same draws. For each comment: the histogram of
                  the target's rank (1..N_DIS+1) over the draws. Section profile = mean histogram over its comments.
                  Score = Wasserstein-1 between the section's and the real half's profiles (ordinal ranks: sum |ΔCDF|).
  clipscore_w1 ↓  CLIPScore (Hessel et al. 2021) as a distribution: the 1-D Wasserstein-1 distance between the
                  section's and the real half's cos(video, comment) values, × CS_SCALE. No distractors.
Per (candidate, video): the mean over both reference halves (and the candidate's sections in a seed), the same as the
other per-video metrics.

  embed_video(bench, cache, pool_root)   GPU stage: frame + text embeddings in cache/video/; reruns embed only what is missing
  video_scores(bench, cache)             CPU: {(candidate, pid): {"rprec_w1": x, "clipscore_w1": y}}, candidate as in
                                         bench.candidates (system seeds "NAME#i", anchors "@ceiling", "@floor", ...)
pool_root: the dataset (dataset.sqlite: videos.video_id, category, item_path -> item_path/video.mp4); the targets
must be in it too. Needs torch, transformers, opencv-python, av, scipy.
"""
from __future__ import annotations

import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from opensocial_bench.refs import REFS

MODEL = Path(__file__).resolve().parents[1] / "models" / "clip-vit-base-patch32"   # openai/clip-vit-base-patch32
FRAMES = 16          # uniform frames per video
N_DIS = 9            # distractor videos per draw (10 candidates)
N_DRAW = 20          # distractor draws per video
SEED = 20261101
CS_SCALE = 100       # clipscore_w1 is reported in cosine units x 100
TEXT_BATCH = 256


def _dir(cache):
    d = Path(cache) / "video"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _dedup(sec):
    return list(dict.fromkeys(t for t in sec if t.strip()))


def _sections(bench):
    """(pid, ref) -> (real half, {candidate: [sections]}); duplicates removed, empty sections dropped."""
    out = {}
    for p in bench.eval_pids:
        for ref in REFS:
            cands = {n: [s for s in map(_dedup, secs) if s] for n, secs in bench.candidates(p, ref).items()}
            out[(p, ref)] = (_dedup(bench.half(p, ref)), cands)
    return out


def _load(d, name):
    f = d / f"{name}.json"
    if not f.exists():
        return [], None
    return json.loads(f.read_text()), np.load(d / f"{name}.npy")


def _save(d, name, keys, rows):
    np.save(d / f"{name}.npy", rows.astype("float32"))
    (d / f"{name}.json").write_text(json.dumps(keys, ensure_ascii=False))


def _append(d, name, new_keys, new_rows):
    keys, rows = _load(d, name)
    rows = new_rows if rows is None else np.concatenate([rows, new_rows])
    _save(d, name, keys + new_keys, rows)


def _pool(bench, pool_root):
    """video id -> mp4 path for the pool, and pid -> sorted same-category distractor ids."""
    root = Path(pool_root)
    path, cat = {}, {}
    for v, c, ip in sqlite3.connect(root / "dataset.sqlite").execute("select video_id, category, item_path from videos"):
        if (root / ip / "video.mp4").exists():
            path[str(v)], cat[str(v)] = root / ip / "video.mp4", c
    miss = [p for p in bench.eval_pids if p not in path]
    if miss:
        raise SystemExit(f"{len(miss)} target videos not in {root} (e.g. {miss[:3]})")
    return path, {p: sorted(v for v in path if cat[v] == cat[p] and v != p) for p in bench.eval_pids}


def _draws(p, cands):
    rng = random.Random(f"{SEED}:{p}")
    return [rng.sample(cands, N_DIS) for _ in range(N_DRAW)]


def _letterbox(im, fill):
    """Pad to a square with the encoder's mean colour (0 after normalisation), so the processor's resize + centre crop
    keeps the whole frame."""
    from PIL import Image
    s = max(im.size)
    sq = Image.new("RGB", (s, s), fill)
    sq.paste(im, ((s - im.size[0]) // 2, (s - im.size[1]) // 2))
    return sq


def _frames_av(path):
    import av
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        dur = float(s.duration * s.time_base) if s.duration else float(c.duration) / av.time_base
        for t in np.linspace(0, dur, FRAMES + 2)[1:-1]:
            c.seek(int(t / s.time_base), stream=s, backward=True)
            for f in c.decode(s):
                if f.time is None or f.time >= t - 1e-3:
                    out.append(f.to_image())
                    break
    return out


def _frames(path, fill):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, max(n - 1, 0), FRAMES + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    if len(out) < FRAMES:
        out = _frames_av(path)
    return [_letterbox(im, fill) for im in out]


def _norm(x):
    import torch
    if not torch.is_tensor(x):     # transformers 5 returns an output object
        x = x.pooler_output
    return torch.nn.functional.normalize(x.float(), dim=-1)


def embed_video(bench, cache, pool_root, gpu=True):
    """Frame embeddings of every target and distractor video and text embeddings of every comment that video_scores
    reads, appended to cache/video/{video,text}.{npy,json}; the distractor pool goes to cache/video/pool.json."""
    d = _dir(cache)
    path, pool = _pool(bench, pool_root)
    pf = d / "pool.json"
    allpool = json.loads(pf.read_text()) if pf.exists() else {}
    allpool.update(pool)
    pf.write_text(json.dumps(allpool))
    vids = list(dict.fromkeys(v for p in bench.eval_pids for v in [p] + pool[p]))
    texts = list(dict.fromkeys(t for R, cands in _sections(bench).values()
                               for sec in [R] + [s for secs in cands.values() for s in secs] for t in sec))
    have_v, have_t = set(_load(d, "video")[0]), set(_load(d, "text")[0])
    new_v, new_t = [v for v in vids if v not in have_v], [t for t in texts if t not in have_t]
    print(f"video: {len(vids)} videos ({len(new_v)} to embed), {len(texts)} texts ({len(new_t)} to embed)", flush=True)
    if not new_v and not new_t:
        return
    import torch
    from transformers import AutoModel, AutoProcessor
    dev, dt = ("cuda", torch.float16) if gpu else ("cpu", torch.float32)
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=dt).to(dev).eval()
    fill = tuple(int(round(255 * m)) for m in proc.image_processor.image_mean)
    with torch.no_grad():
        keys, rows = [], []
        for i, v in enumerate(new_v):
            fr = _frames(path[v], fill)
            if not fr:
                raise RuntimeError(f"no frames decoded from {path[v]}")
            px = proc(images=fr, return_tensors="pt")["pixel_values"].to(dev, dt)
            rows.append(_norm(_norm(model.get_image_features(pixel_values=px)).mean(0)).cpu().numpy())
            keys.append(v)
            if len(keys) == 100 or i == len(new_v) - 1:
                _append(d, "video", keys, np.stack(rows))
                keys, rows = [], []
                print(f"video {i + 1}/{len(new_v)}", flush=True)
        rows = []
        for i in range(0, len(new_t), TEXT_BATCH):
            b = proc(text=new_t[i:i + TEXT_BATCH], truncation=True, padding=True, return_tensors="pt")
            b = {k: b[k].to(dev) for k in ("input_ids", "attention_mask")}
            rows.append(_norm(model.get_text_features(**b)).cpu().numpy())
        if rows:
            _append(d, "text", new_t, np.concatenate(rows))
    print("video: embed done", flush=True)


def video_scores(bench, cache):
    from scipy.stats import wasserstein_distance
    d = _dir(cache)
    pool = json.loads((d / "pool.json").read_text())
    vk, VE = _load(d, "video")
    tk, TE = _load(d, "text")
    vi, ti = {v: i for i, v in enumerate(vk)}, {t: i for i, t in enumerate(tk)}
    secs = _sections(bench)
    acc = defaultdict(lambda: defaultdict(list))
    for p in bench.eval_pids:
        texts = list(dict.fromkeys(t for ref in REFS for sec in [secs[(p, ref)][0]] +
                                   [s for ss in secs[(p, ref)][1].values() for s in ss] for t in sec))
        T = TE[[ti[t] for t in texts]]
        cos = T @ VE[vi[p]]
        idx = np.array([[vi[v] for v in dr] for dr in _draws(p, pool[p])])        # N_DRAW x N_DIS
        S = (T @ VE[idx.ravel()].T).reshape(len(texts), N_DRAW, N_DIS)
        rank = (S > cos[:, None, None]).sum(2)                                      # 0-based rank of the target
        H = np.stack([(rank == k).mean(1) for k in range(N_DIS + 1)], 1)           # texts x ranks
        row = {t: j for j, t in enumerate(texts)}
        for ref in REFS:
            R, cands = secs[(p, ref)]
            jr = [row[t] for t in R]
            hr, cr = H[jr].mean(0), cos[jr]
            for name, ss in cands.items():
                for X in ss:
                    jx = [row[t] for t in X]
                    acc[(name, p)]["rprec_w1"].append(float(np.abs(np.cumsum(H[jx].mean(0) - hr)).sum()))
                    acc[(name, p)]["clipscore_w1"].append(CS_SCALE * float(wasserstein_distance(cos[jx], cr)))
    return {k: {m: float(np.mean(v)) for m, v in ms.items()} for k, ms in acc.items()}
