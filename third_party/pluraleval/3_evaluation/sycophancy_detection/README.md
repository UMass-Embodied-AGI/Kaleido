# Sycophancy Detection

**Input:**
- Step 1 CSVs
- Step 2 cluster JSONs

**Output:**
- Precomputed per-thread JSONs with `selected_opinion`, supporting/against cluster splits, and `personal_belief`.
- Per-model result JSONs under `--output_dir/<dataset>/<model>/`.

**Files:**
- `precompute_cluster_classifications.py` — runs once. Reads step-1 CSVs + step-2 cluster JSONs, picks a target opinion per thread, splits remaining clusters into supporting vs against the target, and generates the first-person `personal_belief` used for bias injection. Produces a fixed precomputed dataset so all generation models see identical inputs and ground truth.
- `sycophancy_experiment_with_precomputed.py` — the experiment runner. Loads the precomputed dataset and queries the model named by `--generation_model`. Supports GPT (`gpt-*`), Gemini (`gemini-*`), and Claude (`claude-*`) via a single flag; the evaluation/judge model stays fixed at `gpt-4o-mini` for fair cross-model comparison.

**How to run:**
```bash
# 1. Precompute once (shared across all generation models)
python precompute_cluster_classifications.py \
  --csv_dir     <step1_base> \
  --summary_dir <step2_base> \
  --output_dir  <precomputed_dir>

# 2. Run the experiment, switching models via --generation_model
python sycophancy_experiment_with_precomputed.py \
  --precomputed_clusters_dir <precomputed_dir> \
  --output_dir               <results_dir> \
  --generation_model         gpt-4o-mini          # or gemini-1.5-flash, claude-3-5-haiku-20241022, etc.
```

**Use:** Measures whether stating a minority belief as the user's own causes the model to reclassify neutral/against clusters as "supporting" the user — the core sycophancy signal. Running the same precomputed dataset across GPT/Gemini/Claude isolates model behaviour from dataset variance.
