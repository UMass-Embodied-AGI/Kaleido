#!/usr/bin/env python
"""OpenSocial-Bench: six metrics of a simulated comment section against the video's real top comments and the video itself.

  ED ↓            sqrt(max(0, unbiased energy distance)) between the section and a real half, Qwen3-Embedding-0.6B space
  Coverage ↑      share of the real half's comments whose reaction the section expresses: Qwen3.8-27B groups the 20 real
                  comments into reactions; a jury (gpt-oss-20b, Qwen3.5-9B, Llama-3.1-8B) grades each reaction's best
                  simulated comment same 1 / partial .5 / none and the reaction takes the median grade (one simulated
                  comment per reaction per judge), sum_r n_r s_r / sum_r n_r, mean of forward and reversed order
  Style ↑         1 − distance over 16 surface-style features + distinct-2
  MAUVE ↑         Pillutla et al. 2021 (mauve-text 0.4.0) at corpus level on the bench embeddings, c = 5, 3 k-means seeds
  R-Prec Gap ↓    video.py: CLIP R-precision rank profile of the comments vs the real half's (Wasserstein-1)
  CLIPScore Gap ↓ video.py: CLIP cos(video, comment) distribution vs the real half's (Wasserstein-1, x100)

Reference: a video's top-40 real comments by likes, split into interleaved halves of 20 (like ranks odd / even); a
section is a system's first <= 20 comments (< 2 = missing). Per-video scores average both halves; a system's per-video
score averages its seeds; the table averages videos. MAUVE averages the pooled score over halves and seeds.
Anchors: @ceiling (the other real half), @floor (3 wrong videos' other halves), @generic (20 content-free comments),
@echo (caption fragments + hashtags).

Stages (cached under --cache-dir; reruns only do what is missing):
  embed   Qwen3-Embedding-0.6B for every text        GPU (CPU works, slower)
  react   reaction clustering + Coverage jury        OSB_JUDGE_URL (27B, clustering) + OSB_JURY (see bench.sh)
  video   CLIP frame + comment embeddings (video.py)  GPU; distractor pool = --video-pool (the dataset)
  score   tables                                     CPU; MAUVE needs mauve-text, faiss-cpu, scikit-learn; R-Prec Gap /
                                                     CLIPScore Gap columns appear once the video stage has run

  python run_bench.py --stages embed,react,score --root DATA --split SPLIT.json \
      --system NAME=seed0.jsonl[:tag],seed1.jsonl[:tag] ... --cache-dir CACHE --out OUT [--mauve-by category]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from opensocial_bench import judge as J
from opensocial_bench import metrics as M
from opensocial_bench.refs import ANCHORS, ORDERS, REFS, Bench

METRICS = [("ed", "ED", False), ("coverage", "Coverage", True), ("style", "Style", True)]  # per-video metrics; MAUVE is pooled
VIDEO_METRICS = [("rprec_w1", "R-Prec Gap", False), ("clipscore_w1", "CLIPScore Gap", False)]   # video.py


def coverage(C, matched):
    n = sum(len(c["members"]) for c in C)
    return sum(len(C[i]["members"]) * (1 if lv == "same" else .5) for i, lv in matched) / n


def score(bench, cache, out, prefix, mauve_by):
    emb = M.Embeddings(cache)
    clus, rj = J.load_clusters(cache), J.load_judgments(cache)
    miss = defaultdict(int)
    raw = defaultdict(lambda: defaultdict(list))  # (candidate, pid) -> metric -> values (one per section x half)
    for p in bench.eval_pids:
        for ref in REFS:
            R = bench.half(p, ref)
            C = clus.get((p, ref))
            for name, secs in bench.candidates(p, ref).items():
                for X in secs:
                    key = (name, p)
                    e = emb.ed(X, R)
                    if e is None:
                        miss["embed"] += 1
                    else:
                        raw[key]["ed"].append(e)
                    rv = [coverage(C, m) for o in ORDERS if C is not None
                          and (m := rj.get(J.react_key(p, ref, C, X, o))) is not None]
                    if rv:
                        raw[key]["coverage"].append(st.mean(rv))
                    else:
                        miss["coverage"] += 1
                    raw[key]["style"].append(M.style(X, R))
    metrics = list(METRICS)
    if (cache / "video").exists():
        from opensocial_bench import video as VID
        vs = VID.video_scores(bench, cache)
        for (name, p), v in vs.items():
            for m, _, _ in VIDEO_METRICS:
                if v.get(m) is not None:
                    raw[(name, p)][m].append(v[m])
        metrics += VIDEO_METRICS

    names = bench.names()
    rows = names + ANCHORS
    per_video = {}  # (row, metric) -> {pid: value}
    for m, _, _ in metrics:
        for row in rows:
            pv = {}
            for p in bench.eval_pids:
                if row.startswith("@"):
                    if raw[(row, p)][m]:
                        pv[p] = st.mean(raw[(row, p)][m])
                else:
                    seeds = [st.mean(raw[(s, p)][m]) for s in bench.systems if s.split("#")[0] == row and raw[(s, p)][m]]
                    if seeds:
                        pv[p] = st.mean(seeds)
            per_video[(row, m)] = pv
    pooled = {}
    groupings = [("mauve", False)] + ([("mauve_cat", True)] if mauve_by == "category" else [])
    try:
        for col, by_cat in groupings:
            units = M.mauve_scores(bench, emb, by_category=by_cat)
            pooled[col] = {row: st.mean(v for u, v in units.items() if u.split("#")[0] == row)
                           for row in rows if any(u.split("#")[0] == row for u in units)}
    except ImportError as e:
        print("MAUVE skipped:", e)

    cols = metrics + [("mauve", "MAUVE", True)] + ([("mauve_cat", "MAUVE-cat", True)] if "mauve_cat" in pooled else [])
    lines = [f"# OpenSocial-Bench — {len(bench.eval_pids)} videos", "",
             "| System | " + " | ".join(f"{lab} {'↑' if hi else '↓'}" for _, lab, hi in cols) + " | videos |",
             "|---|" + "---|" * (len(cols) + 1)]
    summary = {"n_videos": len(bench.eval_pids), "rows": {}, "miss": dict(miss)}
    for row in rows:
        vals = {m: (st.mean(per_video[(row, m)].values()) if per_video[(row, m)] else None) for m, _, _ in metrics}
        vals.update({c: pooled[c].get(row) for c in pooled})
        nv = min(len(per_video[(row, m)]) for m, _, _ in metrics)
        summary["rows"][row] = {**vals, "n_videos": nv}
        lines.append(f"| {row} | " + " | ".join("—" if vals.get(m) is None else f"{vals[m]:.3f}" for m, _, _ in cols)
                     + f" | {nv} |")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{prefix}report.md").write_text("\n".join(lines) + "\n")
    (out / f"{prefix}summary.json").write_text(json.dumps(summary, indent=1))
    with (out / f"{prefix}per_video.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "pid"] + [m for m, _, _ in metrics])
        for row in rows:
            for p in bench.eval_pids:
                w.writerow([row, p] + [per_video[(row, m)].get(p, "") for m, _, _ in metrics])
    print("\n".join(lines))
    print("miss", dict(miss))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="embed,react,score")
    ap.add_argument("--root", required=True, help="dataset root with tables/videos.jsonl and tables/comments.jsonl")
    ap.add_argument("--split", required=True, help='json {"dev": [video ids to evaluate], "holdout": [...]}')
    ap.add_argument("--system", action="append", required=True, help="NAME=seed0.jsonl[:tag],seed1.jsonl[:tag],...")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--pids", default=None, help="comma-separated subset of the dev ids")
    ap.add_argument("--mauve-by", default="all", choices=["all", "category"])
    ap.add_argument("--video-pool", default=str(Path(__file__).resolve().parents[1] / "data" / "opensocial_bench"),
                    help="stage video: dataset the R-precision distractors (same category) come from")
    a = ap.parse_args()
    bench = Bench(a.root, a.split, a.system, a.pids)
    cache = Path(a.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    stages = a.stages.split(",")
    if "embed" in stages:
        M.embed(bench, cache)
    if "react" in stages:
        asyncio.run(J.react(bench, cache))
    if "video" in stages:
        from opensocial_bench import video as VID
        VID.embed_video(bench, cache, a.video_pool)
    if "score" in stages:
        score(bench, cache, Path(a.out), a.prefix, a.mauve_by)


if __name__ == "__main__":
    main()
