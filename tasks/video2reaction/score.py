"""Video2Reaction metrics (the repo's src/metrics.py formulas; TPE = |pred - true| at the true top class) on the test clips that have a
prediction (all 2,070 for a full run). The paper's Kaleido rows are raw (T = 1); TS = the repo's temperature scaling (p^(1/T) fitted on the 100
validation clips) is printed too, for systems that also predicted those. A clip whose labeled section has no V2R label is predicted uniform.
python tasks/video2reaction/score.py name=<pred json> ...   (pred json: {vid: {class: prob}} or label.py output, its "dist")   env KALEIDO_V2R_WORK"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
WK = Path(__import__("os").environ.get("KALEIDO_V2R_WORK") or Path(__file__).resolve().parents[2] / "data/video2reaction/work")
GT = json.load(open(WK / "labels.json"))
C = ["sadness", "disgust", "grief", "fear", "disapproval", "disappointment", "embarrassment", "nervousness", "annoyance", "anger", "confusion", "realization",
     "caring", "curiosity", "relief", "approval", "surprise", "excitement", "amusement", "admiration", "joy"]
VT = {s: (WK / f"vids_{s}.txt").read_text().split(",") for s in ("test", "val")}
def vec(d): x = np.array([float(d.get(c, 0.0)) for c in C]); return x / x.sum() if x.sum() > 0 else np.full(len(C), 1 / len(C))
def metrics(P, D):
    m = {}; n = len(D); j = D.argmax(1)
    m["Cheb"] = np.mean(np.max(np.abs(D - P), 1)); m["KL"] = np.mean([np.sum(D[i] * np.log(D[i] / (P[i] + 1e-10) + 1e-10)) for i in range(n)])
    m["Cla"] = np.mean(np.sqrt(np.sum((D - P) ** 2 / ((D + P) ** 2 + 1e-8), 1))); m["CAD"] = np.mean(np.sum(np.abs(np.cumsum(P, 1) - np.cumsum(D, 1)), 1))
    m["Inter"] = np.mean(np.minimum(D, P).sum(1)); m["Cos"] = np.mean((D * P).sum(1) / np.linalg.norm(D, axis=1) / np.linalg.norm(P, axis=1))
    m["TPE"] = np.mean(np.abs(P[np.arange(n), j] - D[np.arange(n), j])); m["MRR"] = np.mean([1 / (np.where(np.argsort(P[i])[::-1] == j[i])[0][0] + 1) for i in range(n)])
    for k in (1, 2, 3):
        Pk, Tk = np.zeros_like(D, int), np.zeros_like(D, int)
        for i in range(n): Pk[i, np.argsort(P[i])[-k:]] = 1; Tk[i, np.argsort(D[i])[-k:]] = 1
        m[f"F1top{k}"] = f1_score(Tk, Pk, average="weighted", zero_division=0)
    return m
def f1_score(T, P, **_):
    """sklearn f1_score(average="weighted", zero_division=0) on multilabel indicator matrices"""
    tp = (T & P).sum(0); f1 = np.where(T.sum(0) + P.sum(0) > 0, 2 * tp / np.maximum(T.sum(0) + P.sum(0), 1), 0.0); w = T.sum(0)
    return float((f1 * w).sum() / w.sum())
def scale(P, t): Q = P ** (1.0 / t); return Q / Q.sum(1, keepdims=True)
def fit(P, D): return minimize_scalar(lambda t: 0.5 * np.abs(scale(P, t) - D).sum(), bounds=(1e-3, 10), method="bounded").x
COLS = ["Cheb", "KL", "Cla", "CAD", "Inter", "Cos", "TPE", "MRR", "F1top1", "F1top2", "F1top3"]
print("system".ljust(22), "T".rjust(6), *[c.rjust(7) for c in COLS])
D = {s: np.stack([vec(GT[v]) for v in VT[s]]) for s in VT}
for arg in sys.argv[1:]:
    name, f = arg.split("=", 1); X = json.load(open(f)); X = {v: (x["dist"] if isinstance(x, dict) and "dist" in x else x) for v, x in X.items()}
    te = [v for v in VT["test"] if v in X]; Dt = np.stack([vec(GT[v]) for v in te]); Pt = np.stack([vec(X[v]) for v in te])
    m = metrics(Pt, Dt); print(f"{name} raw".ljust(22), f"{1.0:6.2f}", *[f"{m[c]:7.4f}" for c in COLS], f"  ({len(te)} test clips, {sum(not X[v] for v in te)} without a label -> uniform)")
    if all(v in X for v in VT["val"]):
        t = fit(np.stack([vec(X[v]) for v in VT["val"]]), D["val"]); m = metrics(scale(Pt, t), Dt); print(f"{name} TS".ljust(22), f"{t:6.2f}", *[f"{m[c]:7.4f}" for c in COLS])
