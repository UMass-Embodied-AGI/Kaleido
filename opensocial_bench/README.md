# OpenSocial-Bench

Scores a simulated response section of a video against the video's real top comments (four metrics) and against the video itself (two metrics).
The package does not depend on `kaleido`: any system can be scored from a jsonl of its sections.

| Metric | Direction | Definition |
|---|---|---|
| ED | ↓ | sqrt(max(0, unbiased energy distance)) between the section and a real half, Qwen3-Embedding-0.6B (L2-normalised) |
| MAUVE | ↑ | mauve-text 0.4.0, corpus level (all videos' real halves vs one system's sections), bench embeddings, c = 5, 3 k-means seeds |
| Style | ↑ | 1 − mean of 16 surface-feature distances and the distinct-2 distance |
| Coverage | ↑ | Qwen3.8-27B-FP8 groups the 20 real comments into reactions (once per dataset, cached); a jury of three small judges (gpt-oss-20b, Qwen3.5-9B, Llama-3.1-8B-Instruct) each grades every reaction's best simulated comment same 1 / partial .5 / none, and the reaction gets the median of the three; Σ n_r s_r / Σ n_r, mean of forward and reversed order |
| R-Prec Gap | ↓ | CLIP ViT-B/32 (16 uniform frames). Each comment ranks its video among the video and 9 same-category videos, 20 draws → a rank histogram; Wasserstein-1 between the section's mean histogram and the real half's |
| CLIPScore Gap | ↓ | Wasserstein-1 between the section's and the real half's cos(video, comment) values, × 100 |

Reference: the top-40 real comments by likes, split into interleaved halves of 20 (like ranks odd / even). A section is a system's first ≤ 20
comments (fewer than 2 = missing). Per-video scores average both halves; the table averages videos. Anchor rows: `@ceiling` (the other real
half), `@floor` (wrong videos' real comments), `@generic` (content-free comments), `@echo` (caption fragments and hashtags).

## Files

| file | what |
|---|---|
| `make_view.py` | the bench view of the dataset (top-level comments re-ranked by likes, `split.json`) |
| `refs.py` | data loading, reference halves, wrong-video negatives, anchors, system sections |
| `judge.py` | reaction clustering (27B) and Coverage grading by the jury (stage `react`) |
| `video.py` | CLIP frame / comment embeddings (stage `video`), R-Prec Gap and CLIPScore Gap |
| `metrics.py` | text embeddings (stage `embed`), ED, Style, MAUVE |
| `run_bench.py` | command line, Coverage scoring, report |
| `bench.sh` | all stages on the score-phase servers of `scripts/serve.sh` |

## Run

```bash
python -m opensocial_bench.make_view data/opensocial_bench data/opensocial_bench/bench_view      # once
bash scripts/serve.sh start configs/b200x4.sh score runs/servers_score
bash opensocial_bench/bench.sh runs/servers_score data/opensocial_bench/bench_view cache/bench runs/my_bench mysystem=path/to/sections.jsonl
bash scripts/serve.sh stop runs/servers_score
```

- Section files: jsonl rows `{"pid": <video id>, "system": <name>, "comments": [{"text": ...}, ...]}` in display order. `NAME=a.jsonl,b.jsonl` averages several seeds; `a.jsonl:tag` keeps rows with `system == tag`.
- Stages: `embed` and `video` use a GPU (`models/Qwen3-Embedding-0.6B`, `models/clip-vit-base-patch32`); `react` needs `OSB_JUDGE_URL` (Qwen3.8-27B-FP8) and `OSB_JURY` (`gptoss20=<url>,qwen9=<url>,llama8=<url>`), which `bench.sh` sets; `score` is CPU only.
- Outputs: `report.md`, `summary.json`, `per_video.csv` (per-video values for paired tests).
- The cache (`--cache-dir`: embeddings, clusters, grades) is appended to. Later runs on the same videos reuse the clusters and only need the jury.
