"""Data and reference protocol of OpenSocial-Bench: videos, real reference halves, wrong-video negatives, anchors, system sections.

Dataset root (the view of the dataset made by make_view.py):
  ROOT/tables/videos.jsonl     one row per video: video_id (or source.video_id), caption, hashtags, category, keyword,
                               metrics.views (fields may also sit under video / source / source.retrieval)
  ROOT/tables/comments.jsonl   one row per real comment: video_id, text, digg_count (likes), rank (1 = most liked);
                               comments_deep.jsonl is used instead when it exists
Split file: {"dev": [video ids to evaluate], "holdout": [...]}; dev + holdout = the pool the wrong-video negatives come from.
System file (jsonl): one row per (video, seed) section, {"pid": <video id>, "system": <tag>, "comments": [{"text": ...}, ...]}
in display order; NAME=file:tag keeps only rows whose "system" equals tag.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

B = 20                      # section length and reference half size
REFS = ("odd", "even")      # the two interleaved halves of the top-40
ORDERS = ("fwd", "rev")     # judge candidate order
N_NEG = 3                   # wrong videos behind @floor
ANCHORS = ["@ceiling", "@floor", "@generic", "@echo"]
GENERIC_COMMENTS = [
    "this is so cool", "love this 😍", "🔥🔥🔥", "wow", "omg 😂😂", "no way",
    "I need this", "so good", "amazing ❤️", "who else is watching this at 3am",
    "first", "lol", "this made my day", "facts", "😭😭😭", "the way I screamed",
    "obsessed", "pov: you found this", "real", "ok but why is this so relatable"]


def other(ref):
    return "even" if ref == "odd" else "odd"


def load_videos(root):
    """video id -> {caption, hashtags, category, keyword, n_views, real_comments (texts, most liked first)}"""
    root = Path(root)
    comments = defaultdict(list)
    deep = root / "tables" / "comments_deep.jsonl"
    for line in open(deep if deep.exists() else root / "tables" / "comments.jsonl", encoding="utf-8"):
        if line.strip():
            c = json.loads(line)
            comments[str(c["video_id"])].append(c)
    items = {}
    for line in open(root / "tables" / "videos.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        src, vid = rec.get("source") or {}, rec.get("video") or {}
        ret = rec.get("retrieval") or src.get("retrieval") or {}
        pid = str(rec.get("video_id") or src.get("video_id"))
        cs = sorted(comments.get(pid, []), key=lambda c: (c.get("rank") or 10 ** 9, -(c.get("digg_count") or 0)))
        items[pid] = {"caption": rec.get("caption") or vid.get("caption") or "",
                      "hashtags": rec.get("hashtags") or vid.get("hashtags") or [],
                      "category": rec.get("category") or src.get("category") or "",
                      "keyword": rec.get("keyword") or src.get("keyword") or ret.get("hashtag") or "",
                      "n_views": (rec.get("metrics") or {}).get("views"),
                      "real_comments": [c["text"] for c in cs]}
    return items


class Bench:
    def __init__(self, root, split, systems, pids=None):
        sp = json.loads(Path(split).read_text())
        self.pids = [str(p) for p in sp["dev"]]
        if pids:
            keep = set(pids.split(","))
            self.pids = [p for p in self.pids if p in keep]
        self.pool = list(dict.fromkeys(str(p) for k in ("dev", "holdout") for p in sp.get(k, [])))
        allv = load_videos(root)
        self.items = {p: allv[p] for p in self.pool}
        # one entry per seed file, "NAME#i", so seeds stay separate until the per-video mean
        self.systems = {}
        for spec in systems:
            name, rest = spec.split("=", 1)
            for i, f in enumerate(rest.split(",")):
                path, _, tag = f.partition(":")
                secs = defaultdict(list)
                for line in Path(path).read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        if not tag or r.get("system") == tag:
                            secs[str(r["pid"])].append([c["text"] for c in r["comments"][:B]])
                self.systems[f"{name}#{i}"] = dict(secs)
        # a video is evaluated only if every system seed has a section for it
        self.eval_pids = [p for p in self.pids if all(s.get(p) for s in self.systems.values())]
        self.negs = {p: self._negatives(p) for p in self.eval_pids}
        self.desc = {p: (self.items[p]["caption"] + " | #" + " #".join(self.items[p]["hashtags"][:6]) +
                         f" | {self.items[p]['category']} / {self.items[p]['keyword']}") for p in self.pool}

    def names(self):
        return list(dict.fromkeys(s.split("#")[0] for s in self.systems))

    def _lv(self, p):
        return math.log10(max(1, self.items[p]["n_views"] or 1))

    def _negatives(self, p):
        """Same-keyword videos first, then same-category, each group by closest log-views."""
        by_views = lambda qs: sorted(qs, key=lambda q: abs(self._lv(q) - self._lv(p)))  # noqa: E731
        it = self.items
        kw = by_views([q for q in self.pool if q != p and it[q]["keyword"] == it[p]["keyword"]])
        cat = by_views([q for q in self.pool if q != p and q not in kw and it[q]["category"] == it[p]["category"]])
        return (kw + cat)[:N_NEG]

    def half(self, q, ref):
        """Reference half of video q: like ranks 1,3,..,39 (odd) or 2,4,..,40 (even), kept in like order."""
        cs = self.items[q]["real_comments"][:2 * B]
        return cs[0::2] if ref == "odd" else cs[1::2]

    def echo(self, p):
        """Caption-copying cheat: 6-word caption fragments and hashtags as comments."""
        it = self.items[p]
        words = re.sub(r"#\S+", "", it["caption"]).split()
        chunks = [" ".join(words[i:i + 6]) for i in range(0, len(words), 6)]
        base = [c for c in chunks + ["#" + h for h in it["hashtags"]] if c.strip()] or [it["keyword"]]
        return [base[i % len(base)] + ("" if i < len(base) else " " + "!" * (i // len(base))) for i in range(B)]

    def candidates(self, p, ref):
        """name -> list of sections scored against reference half `ref` of video p (systems: one per seed)."""
        out = {"@ceiling": [self.half(p, other(ref))],
               "@floor": [self.half(q, other(ref)) for q in self.negs[p]],
               "@generic": [GENERIC_COMMENTS[:B]], "@echo": [self.echo(p)]}
        for s, secs in self.systems.items():
            out[s] = [sec[:B] for sec in secs.get(p, []) if len(sec) >= 2]
        return out

    def all_texts(self):
        texts = list(GENERIC_COMMENTS)
        for q in dict.fromkeys(self.eval_pids + [q for p in self.eval_pids for q in self.negs[p]]):
            texts += self.half(q, "odd") + self.half(q, "even")
        for p in self.eval_pids:
            texts += self.echo(p)
            for secs in self.systems.values():
                for sec in secs[p]:
                    texts += sec
        return list(dict.fromkeys(texts))
