"""MF-LLM metrics (ours: the released code has no metric script).

Reads <run>/labels/<event>_eval.csv from evaluate_gpt_batch.py, writes <run>/metrics.json and, with
--table, a markdown table of all runs next to the paper's Table 1 rows (Qwen2-1.5B, GPT-4o-mini).

  python mf_llm/evaluate/metrics.py --run runs/lab/mfllm/state_q15 runs/lab/mfllm/mf_q15 --table runs/lab/mfllm/table.md

Built from the paper's text (Sec. 4.2, App. B). The paper gives one line per metric and no formula, so
Wasserstein and F1 follow the readings that reproduce its Table 1 scale on our 8 runs:
- Agents: only simulated ones (warm-up batches copy the real comments).
- Dimensions: the 8 categorical labels of the labeling prompt (keywords excluded).
- A timestep is one batch of 16 agents ("the 16 nearest agents"); per step and dimension, p = real
  label distribution, q = generated one, each over the agents with a valid label.
- KL = KL(p || q), both smoothed with eps (default 1e-6) and renormalised.
- Wasserstein: per step, scipy.stats.wasserstein_distance between the real and generated label shares of
  all dimensions, concatenated. This treats the shares as sample values, not as a distance between labels,
  so it is blind to swapped labels (p = [1, 0], q = [0, 1] gives 0).
- DTW between the real and generated sequences of per-step distributions, step cost = total variation,
  divided by the number of steps.
- Macro / Micro F1 ("accuracy of generated decisions in terms of class distribution"): per step, the real
  and generated label counts are compared, true positives of a class = min(real count, generated count).
  Micro F1 pools the classes; Macro F1 averages all classes of the dimension, a class absent from both
  counting 0 (as sklearn's f1_score with labels= does).
- NLL: mean of run_mf_batch.py's log_prob (cross-entropy of the real comment); none for API models.
KL, Wasserstein and F1 are averaged over steps, every metric over dimensions, then over events. Events with
no simulated agents (fewer replies than the warm-up) are skipped and listed under "skipped".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

DIMS = {
    "rumor": ["spread", "counter"],
    "sentiment_state": ["angry", "calm", "happy", "sad", "fear", "surprise"],
    "sentiment_tendency": ["positive", "negative", "neutral"],
    "behavior_type": ["comment", "share"],
    "stance": ["support", "oppose", "neutral"],
    "belief_degree": ["believe", "doubt"],
    "subjectivity": ["subjective", "objective"],
    "intent_classification": ["question", "promotion", "opinion"],
}
METRICS = ["KL", "Wass", "DTW", "MacroF1", "MicroF1", "NLL"]
# Table 1, the backbones we run
PAPER = {
    "Qwen2-1.5B": {
        "State": [0.966, 0.068, 0.166, 0.463, 0.823, 4.138],
        "Recent": [1.277, 0.077, 0.202, 0.441, 0.799, 4.056],
        "Popular": [1.288, 0.080, 0.199, 0.435, 0.792, 4.080],
        "MF-LLM": [0.645, 0.065, 0.152, 0.486, 0.839, 4.085],
        "MF-LLM IB-Tune": [0.512, 0.062, 0.138, 0.495, 0.846, 2.809],
    },
    "GPT-4o-mini": {
        "State": [4.172, 0.127, 0.420, 0.337, 0.653, None],
        "Recent": [6.728, 0.145, 0.485, 0.270, 0.625, None],
        "Popular": [5.591, 0.128, 0.447, 0.316, 0.650, None],
        "MF-LLM": [1.647, 0.100, 0.329, 0.399, 0.724, None],
    },
}
ALG_NAMES = {"state": "State", "pre": "Recent", "hot": "Popular", "mf": "MF-LLM"}


def counts(labels: pd.Series, cats: list[str]) -> np.ndarray | None:
    labels = labels[labels.isin(cats)]
    if labels.empty:
        return None
    return labels.value_counts().reindex(cats, fill_value=0).to_numpy(float)


def kl(p: np.ndarray, q: np.ndarray, eps: float) -> float:
    p, q = (p + eps) / (1 + eps * len(p)), (q + eps) / (1 + eps * len(q))
    return float(np.sum(p * np.log(p / q)))


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def dtw(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    n, m = len(a), len(b)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = tv(a[i - 1], b[j - 1]) + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / max(n, m))


def f1s(rc: np.ndarray, gc: np.ndarray) -> tuple[float, float]:
    tp, total = np.minimum(rc, gc), rc + gc
    per_class = np.divide(2 * tp, total, out=np.zeros_like(total), where=total > 0)
    return float(per_class.mean()), float(2 * tp.sum() / total.sum())


def event_metrics(df: pd.DataFrame, run_args: dict, eps: float) -> dict:
    sim = df[df["step"] * run_args["batch_size"] >= run_args["simulation_start"]]
    seqs = {dim: {"KL": [], "MacroF1": [], "MicroF1": [], "real": [], "gen": []} for dim in DIMS}
    wass = []
    for _, g in sim.groupby("step", sort=True):
        real_shares, gen_shares = [], []
        for dim, cats in DIMS.items():
            rc, gc = counts(g[f"real_{dim}"], cats), counts(g[f"gen_{dim}"], cats)
            if rc is None or gc is None:
                continue
            p, q = rc / rc.sum(), gc / gc.sum()
            s = seqs[dim]
            s["KL"].append(kl(p, q, eps))
            macro, micro = f1s(rc, gc)
            s["MacroF1"].append(macro)
            s["MicroF1"].append(micro)
            s["real"].append(p)
            s["gen"].append(q)
            real_shares.append(p)
            gen_shares.append(q)
        if real_shares:
            wass.append(wasserstein_distance(np.concatenate(real_shares), np.concatenate(gen_shares)))
    per_dim = {dim: {"KL": np.mean(s["KL"]), "DTW": dtw(s["real"], s["gen"]),
                     "MacroF1": np.mean(s["MacroF1"]), "MicroF1": np.mean(s["MicroF1"])}
               for dim, s in seqs.items() if s["KL"]}
    out = {m: float(np.mean([d[m] for d in per_dim.values()])) for m in ["KL", "DTW", "MacroF1", "MicroF1"]}
    out["Wass"] = float(np.mean(wass))
    log_prob = pd.to_numeric(sim.drop_duplicates("step")["log_prob"], errors="coerce").dropna()
    out["NLL"] = None if log_prob.empty or (log_prob == 10).all() else float(log_prob.mean())
    out["agents"], out["steps"], out["dims"] = len(sim), int(sim["step"].nunique()), per_dim
    return out


def score_run(run: Path, eps: float) -> dict:
    run_args = json.loads((run / "args.json").read_text())
    events, skipped = {}, []
    for event in run_args["events"].split(","):
        gen = pd.read_csv(run / "gen" / f"{event}.csv")
        if not (gen["step"] * run_args["batch_size"] >= run_args["simulation_start"]).any():
            skipped.append(event)
            continue
        path = run / "labels" / f"{event}_eval.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}: labeling is not finished")
        events[event] = event_metrics(pd.read_csv(path, encoding="utf-8-sig"), run_args, eps)
    mean = {}
    for m in METRICS:
        vals = [e[m] for e in events.values() if e[m] is not None]
        mean[m] = float(np.mean(vals)) if vals else None
    result = {"run": str(run), "alg": run_args["alg"], "model": run_args["model"], "eps": eps,
              "mean": mean, "n_events": len(events), "skipped": skipped, "events": events}
    (run / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def fmt(v: float | None) -> str:
    return "–" if v is None else f"{v:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, type=Path, help="run directories")
    ap.add_argument("--eps", type=float, default=1e-6, help="KL smoothing")
    ap.add_argument("--table", type=Path, default=None, help="write a markdown table of all runs here")
    args = ap.parse_args()

    results = [score_run(run, args.eps) for run in args.run]
    lines = ["| Method | Run | Events | " + " | ".join(METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    for r in results:
        name = ALG_NAMES.get(r["alg"], r["alg"])
        lines.append(f"| {name} | {Path(r['run']).name} | {r['n_events']} | "
                     + " | ".join(fmt(r["mean"][m]) for m in METRICS) + " |")
    for backbone, rows in PAPER.items():
        for name, vals in rows.items():
            lines.append(f"| {name} | paper, {backbone} | 14 | " + " | ".join(fmt(v) for v in vals) + " |")
    table = "\n".join(lines)
    print(table)
    if args.table:
        args.table.write_text(table + "\n\nKL, Wass, DTW, NLL: lower is better. F1: higher is better. "
                              "Metric definitions: mf_llm/evaluate/metrics.py.\n")


if __name__ == "__main__":
    main()
