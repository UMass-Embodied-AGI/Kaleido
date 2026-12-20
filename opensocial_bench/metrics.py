"""Non-LLM parts of OpenSocial-Bench: embeddings + ED, Style, MAUVE. Coverage scoring from cached judge output is in run_bench.py."""
from __future__ import annotations

import json
import math
import os
import re
import statistics as st
from collections import defaultdict
from multiprocessing import Pool

from opensocial_bench.refs import REFS

EMBED_MODEL = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "models" / "Qwen3-Embedding-0.6B")   # Qwen/Qwen3-Embedding-0.6B


# ------------------------------------------------------------------ embeddings, ED
def embed(bench, cache, model_name=EMBED_MODEL):
    """Qwen3-Embedding last-token pooling, L2-normalised, max 128 tokens; cached per text (context-free)."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    known, mats = [], []
    if (cache / "embed_texts.json").exists():
        known = json.loads((cache / "embed_texts.json").read_text())
        mats = [np.load(cache / "embeddings.npy")]
    have = set(known)
    todo = [t for t in bench.all_texts() if t not in have]
    if todo:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        model = AutoModel.from_pretrained(model_name, dtype=torch.float16 if dev == "cuda" else torch.float32)
        model = model.to(dev).eval()
        with torch.no_grad():
            for i in range(0, len(todo), 256):
                b = tok(todo[i:i + 256], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                h = model(**b).last_hidden_state[:, -1].float()
                mats.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy().astype("float32"))
        known += todo
        np.save(cache / "embeddings.npy", np.concatenate(mats))
        (cache / "embed_texts.json").write_text(json.dumps(known, ensure_ascii=False))
    print(f"[embed] {len(todo)} new texts, {len(known)} cached", flush=True)


class Embeddings:
    def __init__(self, cache):
        import numpy as np
        self.np = np
        self.E = np.load(cache / "embeddings.npy") if (cache / "embeddings.npy").exists() else None
        self.idx = ({t: i for i, t in enumerate(json.loads((cache / "embed_texts.json").read_text()))}
                    if self.E is not None else {})

    def energy(self, A, B):
        """Unbiased (U-statistic) energy distance between two comment sets, Euclidean distance on unit vectors;
        its expectation is 0 when both are draws from the same distribution, so a single value can be < 0."""
        if self.E is None or any(t not in self.idx for t in A + B) or len(A) < 2 or len(B) < 2:
            return None
        np = self.np
        a, b = self.E[[self.idx[t] for t in A]], self.E[[self.idx[t] for t in B]]
        d = lambda x, y: np.sqrt(np.clip(2 - 2 * x @ y.T, 0, None))  # noqa: E731
        na, nb = len(a), len(b)
        return float(2 * d(a, b).mean() - d(a, a).sum() / (na * (na - 1)) - d(b, b).sum() / (nb * (nb - 1)))

    def ed(self, X, R):
        e = self.energy(X, R)
        return None if e is None else math.sqrt(max(0.0, e))


# ------------------------------------------------------------------ Style
# 16 surface features: how a comment is written (length, emoji, punctuation, casing, register), never what it says.
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿\U0001F900-\U0001F9FF⭐❤]")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_ELONG_RE = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)
_REP_PUNCT_RE = re.compile(r"[!?！？.]{2,}")
_CAPS_WORD_RE = re.compile(r"\b[A-Z]{3,}\b")
_SLANG_RE = re.compile(
    r"\b(lol|lmao|lmfao|omg|bro|bruh|fr|ngl|tbh|idk|imo|pov|rn|sis|bestie|slay|"
    r"haha+|hehe+|ahah+|ok+|yall|y'all|gonna|wanna|u|ur)\b", re.IGNORECASE)
_FIRST_RE = re.compile(r"\b(i|me|my|mine|i'm|im|i've|we|our)\b", re.IGNORECASE)
_SECOND_RE = re.compile(r"\b(you|your|u|ur|you're|youre)\b", re.IGNORECASE)

# name -> (kind, scale); continuous scales are fixed constants (~ the corpus std on real TikTok comments)
FEATURES = {
    "log_chars": ("cont", 1.0), "n_words": ("cont", 8.0), "n_emoji": ("cont", 2.0),
    "has_emoji": ("bin", 1.0), "emoji_only": ("bin", 1.0), "question": ("bin", 1.0), "exclaim": ("bin", 1.0),
    "rep_punct": ("bin", 1.0), "no_terminal_punct": ("bin", 1.0), "all_lower": ("bin", 1.0), "caps_word": ("bin", 1.0),
    "elongation": ("bin", 1.0), "slang": ("bin", 1.0), "mention_or_tag": ("bin", 1.0), "first_person": ("bin", 1.0),
    "second_person": ("bin", 1.0),
}


def comment_features(text):
    t = text or ""
    stripped = t.strip()
    letters = "".join(_WORD_RE.findall(t))
    n_emoji = len(EMOJI_RE.findall(t))
    no_emoji = EMOJI_RE.sub("", stripped).strip()
    return {
        "log_chars": math.log1p(len(stripped)),
        "n_words": float(len(_WORD_RE.findall(t))),
        "n_emoji": float(min(n_emoji, 10)),
        "has_emoji": float(n_emoji > 0),
        "emoji_only": float(n_emoji > 0 and not _WORD_RE.search(no_emoji)),
        "question": float("?" in t or "？" in t),
        "exclaim": float("!" in t or "！" in t),
        "rep_punct": float(bool(_REP_PUNCT_RE.search(t))),
        "no_terminal_punct": float(bool(no_emoji) and no_emoji[-1] not in ".!?。！？…"),
        "all_lower": float(bool(letters) and letters == letters.lower() and letters != letters.upper()),
        "caps_word": float(bool(_CAPS_WORD_RE.search(t))),
        "elongation": float(bool(_ELONG_RE.search(t))),
        "slang": float(bool(_SLANG_RE.search(t))),
        "mention_or_tag": float("@" in t or "#" in t),
        "first_person": float(bool(_FIRST_RE.search(t))),
        "second_person": float(bool(_SECOND_RE.search(t))),
    }


def _w1(a, b):
    """1-D Wasserstein-1 between two empirical samples (exact, via quantiles)."""
    if not a or not b:
        return 0.0
    a, b = sorted(a), sorted(b)
    pts = sorted(set(a) | set(b))
    total, ia, ib = 0.0, 0, 0
    for lo, hi in zip(pts, pts[1:]):
        while ia < len(a) and a[ia] <= lo:
            ia += 1
        while ib < len(b) and b[ib] <= lo:
            ib += 1
        total += abs(ia / len(a) - ib / len(b)) * (hi - lo)
    return total


def style_components(A, B):
    """Per-feature distance: continuous = W1 / scale (capped at 1); binary = |rate difference|."""
    fa, fb = [comment_features(t) for t in A], [comment_features(t) for t in B]
    out = {}
    for name, (kind, scale) in FEATURES.items():
        xa, xb = [f[name] for f in fa], [f[name] for f in fb]
        if kind == "cont":
            out[name] = min(1.0, _w1(xa, xb) / scale)
        else:
            out[name] = abs(sum(xa) / max(1, len(xa)) - sum(xb) / max(1, len(xb)))
    return out


def distinct2(texts):
    bi = []
    for t in texts:
        w = [x.lower() for x in _WORD_RE.findall(t)]
        bi += list(zip(w, w[1:]))
    return len(set(bi)) / len(bi) if bi else 1.0


def style(X, R):
    """1 − mean of the 16 feature distances and the distinct-2 distance (|Δ| / .25, capped at 1)."""
    comps = list(style_components(X, R).values())
    comps.append(min(1.0, abs(distinct2(X) - distinct2(R)) / 0.25))
    return 1 - st.mean(comps)


# ------------------------------------------------------------------ MAUVE
_FEATS = {}


def _mauve_task(t):
    import mauve
    gid, unit, seed = t
    P, Q = _FEATS[gid]["@real"], _FEATS[gid][unit]
    if len(P) < 20 or len(Q) < 20:
        return gid, unit, seed, None
    m = mauve.compute_mauve(p_features=P, q_features=Q, mauve_scaling_factor=5, seed=seed, verbose=False)
    return gid, unit, seed, m.mauve


def mauve_scores(bench, emb, by_category):
    """unit (system seed / anchor) -> MAUVE. P = all real reference halves pooled, Q = the unit's sections pooled, one
    pool per half (and per category if by_category); mean over 3 k-means seeds, the halves (and categories)."""
    import numpy as np
    _FEATS.clear()
    pools = defaultdict(lambda: defaultdict(list))  # group id -> unit -> texts
    for p in bench.eval_pids:
        g = bench.items[p]["category"] if by_category else "all"
        for ref in REFS:
            gid = f"{g}|{ref}"
            pools[gid]["@real"] += bench.half(p, ref)
            for name, secs in bench.candidates(p, ref).items():
                for X in (secs[:1] if name == "@floor" else secs):
                    pools[gid][name] += X
    for gid, d in pools.items():
        _FEATS[gid] = {u: np.stack([emb.E[emb.idx[t]] for t in texts if t in emb.idx]) for u, texts in d.items()}
    tasks = [(gid, u, s) for gid in _FEATS for u in _FEATS[gid] if u != "@real" for s in range(3)]
    acc = defaultdict(lambda: defaultdict(list))  # unit -> group -> values
    with Pool(int(os.environ.get("NPROC", "8"))) as pool:
        for gid, u, s, v in pool.imap_unordered(_mauve_task, tasks):
            if v is not None:
                acc[u][gid.split("|")[0]].append(v)
    return {u: st.mean(st.mean(v) for v in g.values()) for u, g in acc.items()}
