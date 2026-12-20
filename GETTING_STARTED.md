# Getting Started

Everything runs on one node with 4 B200 GPUs (`configs/b200x4.sh`, the default) or 8 (`configs/b200x8.sh`). Another GPU layout is a new
config file: it lists which vLLM servers go on which GPU for each phase (`gen`, `score`, `label`).

## 1. Environments

Two Python environments:

- **client** (Python 3.12): `pip install -r requirements.txt`. It runs the pipeline, the embeddings and the metrics.
- **servers**: vLLM 0.30.0 (`pip install vllm==0.30.0`; CUDA 12.8+ for B200). Gemma 4 image input needs vLLM ≥ 0.30.

```bash
cp env.example.sh env.sh   # then edit: KALEIDO_PY (client python), vLLM on PATH, cache dirs, OPENAI_API_KEY (paid scoring only)
```

`env.sh` is sourced by every script; nothing else in the repo names a machine path. `ffmpeg` must be on PATH for the data preparation.

## 2. Models

Every model goes to `models/<name>` as a Hugging Face snapshot (or a link to one):

```bash
huggingface-cli download google/gemma-4-12B-it --local-dir models/gemma-4-12B-it
```

| `models/<name>` | Hugging Face repo | used for |
|---|---|---|
| `gemma-4-12B` | `google/gemma-4-12B` | Kaleido: base-model sampling (Stage I), writers (Stage II) |
| `gemma-4-12B-it` | `google/gemma-4-12B-it` | Kaleido: synopsis, agent, key point analysis, readers; writers of the downstream tasks |
| `Qwen3-Embedding-0.6B` | `Qwen/Qwen3-Embedding-0.6B` | Kaleido and OpenSocial-Bench: text embeddings |
| `Qwen3.8-27B-FP8` | `Qwen/Qwen3.8-27B-FP8` | OpenSocial-Bench: groups each video's real comments into reactions (once, cached) |
| `gpt-oss-20b` | `openai/gpt-oss-20b` | OpenSocial-Bench: Coverage jury |
| `Qwen3.5-9B` | `Qwen/Qwen3.5-9B` | OpenSocial-Bench: Coverage jury |
| `Llama-3.1-8B-Instruct` | `meta-llama/Llama-3.1-8B-Instruct` | OpenSocial-Bench: Coverage jury; Video2Reaction labeler |
| `clip-vit-base-patch32` | `openai/clip-vit-base-patch32` | OpenSocial-Bench: R-Prec Gap, CLIPScore Gap |
| `Qwen2.5-14B-Instruct` | `Qwen/Qwen2.5-14B-Instruct` | Video2Reaction labeler |
| `DeepSeek-R1-Distill-Qwen-7B` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | Video2Reaction labeler |

The first three generate; the next five score the main experiment; the last two (with Llama) label Video2Reaction. `scripts/serve.sh`
starts each server under the name the code expects.

## 3. Data

Everything goes under `data/` (paths in `kaleido/paths.py`). OpenSocial-Bench and the writer exemplars are shared on request: fill out the
[request form](https://docs.google.com/forms/d/e/1FAIpQLSeT4c1ZnBuJEi9Uv_xTUMbhBljbHEmxMKyLQdrAg-HdP_nQTg/viewform) and we will send you the
download link.

**Privacy.** The released data carries no personal information about commenters: no usernames, display names, user IDs, avatars or
profile fields, and usernames mentioned in comment text are replaced with `@user`. Each comment keeps only its text, like and reply counts,
posting time and comment ID. Each video keeps its public link, caption and the creator's public display name, which the model input shows.

### OpenSocial-Bench: `data/opensocial_bench/`

1. Unpack `opensocial_bench.tar.xz` into `data/`. It holds `tables/videos.csv` (one row per video: id, public link, caption, posting time,
   duration, category, `item_path`), `tables/comments.jsonl` (each video's 40 most-liked top-level comments, the references of the bench),
   `dataset.sqlite` (the same videos and comments, read by the bench view and the R-Prec distractor pool), `vids_test.txt` (the 1,000
   video ids) and `items/<type>/<category>/<video id>/` with `metadata.json` and `asr.json` (the Whisper transcript).
2. Put each video at `<item_path>/video.mp4`; `metadata.json` gives its size and sha256 to check the file.
3. Model inputs and the bench view:
   ```bash
   python scripts/main/prep_bundles.py data/opensocial_bench data/opensocial_bench/bundles      # platform, creator, caption, posting date, duration
   python scripts/main/prep_media.py data/opensocial_bench data/opensocial_bench/video_pre      # frames at 2 fps, 16 kHz audio, the transcript
   python -m opensocial_bench.make_view data/opensocial_bench data/opensocial_bench/bench_view  # top-level comments re-ranked by likes
   ```

### Writer exemplars: `data/exemplars/`

Unpack `exemplars.tar.xz` into `data/`: earlier videos (`tables/videos.csv`: id, public link, caption, posting time) and their 80
most-liked top-level comments (`tables/comments.jsonl`). No video is needed. For each viewer group, the writer page shows the 10 earlier
videos whose comments are nearest the group's reading, with 20 comments each (`kaleido/s2/exemplars.py`).

### Outside knowledge for the agent's search tool: `data/asof_search/`

The `search` tool answers as of the posting date from English Wikipedia monthly dumps, Urban Dictionary and Reddit (Arctic Shift).
Urban Dictionary and Arctic Shift are queried live through their public APIs. For Wikipedia, download the
`enwiki-<date>-pages-articles-multistream-index.txt.bz2` file of each dump in `kaleido/s1/tools.py` (`DATES`: 20260401, 20260501,
20260601, 20260701, 20260801) to `data/asof_search/wiki_index/`, then build the title index:

```bash
python -m kaleido.s1.tools build-wiki 20260401,20260501,20260601,20260701,20260801   # -> data/asof_search/wiki_db/
```

Page text is fetched on demand from the matching `pages-articles-multistream.xml.bz2` by HTTP byte range, and every HTTP response is
cached in `data/asof_search/http_cache.jsonl`, so a rerun replays its lookups offline.

### Downstream tasks

The downstream datasets are not redistributed here: download them from their authors. The gpt-4o-mini labels that their scoring needs are
made by the commands of section 5 (paid).

- **Video2Reaction** `data/video2reaction/`: `test.json` and `val.json` of the Hugging Face release
  [infofusionlab/Video2Reaction](https://huggingface.co/datasets/infofusionlab/Video2Reaction) as `hf/test.json`, `hf/val.json`, and the key
  frames of the clips as `key_frames/<clip id>/` (`index.csv` + jpgs), from the authors' video release
  ([access form](https://forms.gle/krfWR4EkEsKXnzDC9)). Then `python tasks/video2reaction/prep.py` writes `data/video2reaction/work/`
  (16 key frames per clip, descriptions, labels, `vids_test.txt` = the 2,070 test clips).
- **WildSCOPE** `data/wildscope/`: PluralEval's
  [data.zip](https://drive.google.com/file/d/1lUiotUK_Kb03VoSF6WnScB_qjo2tDt6u/view?usp=sharing)
  ([repository](https://github.com/GaganVM/ACL26-PluralEval)) unpacked as `data/wildscope/final/<subreddit>/{opinions,clustersummaries}`.
  The evaluated threads are chosen with the authors' procedure, which makes paid gpt-4o-mini calls (about $7):
  ```bash
  python tasks/wildscope/ws_run.py split --run runs/ws_split --max-usd 10   # -> data/wildscope/full/ (the paper kept 909 threads: 415 / 309 / 185)
  ```
- **MF-LLM Weibo** `data/mfllm_weibo/`: the Weibo test events of the [MF-LLM repository](https://github.com/Miracle1207/Mean-Field-LLM)
  (`mf_llm/data/rumdect/Weibo/test/<mid>.json`; the task uses 20 of them):
  ```bash
  git clone https://github.com/Miracle1207/Mean-Field-LLM third_party_data/Mean-Field-LLM
  mkdir -p data/mfllm_weibo && ln -s $PWD/third_party_data/Mean-Field-LLM/mf_llm/data/rumdect/Weibo/test data/mfllm_weibo/events
  ```

## 4. Main experiment

```bash
bash scripts/main/run.sh runs/main data/opensocial_bench/vids_test.txt
```

This starts the generation servers, runs Stage I (`runs/main/s1`) and Stage II (`runs/main/s2/sections.jsonl`), swaps in the scoring
servers and writes `runs/main/bench/report.md`. Each step resumes from what exists, so a stopped run can be restarted with the same command.

The steps can also run one by one, with the servers of `scripts/serve.sh` started by hand:

```bash
bash scripts/serve.sh start configs/b200x4.sh gen runs/main/servers
export KALEIDO_DOMAIN=video KALEIDO_EMB_GPU=3 KALEIDO_IT_URLS=@runs/main/servers/urls_it.txt \
       KALEIDO_TOOL_URLS=@runs/main/servers/urls_gemma_tool.txt KALEIDO_BASE_URLS=@runs/main/servers/urls_gemma_base.txt
bash scripts/s1.sh runs/main/s1 data/opensocial_bench/vids_test.txt      # Stage I: perspective map
bash scripts/main/s2.sh runs/main/s1 runs/main/s2 0                       # Stage II: population simulation
bash scripts/serve.sh stop runs/main/servers
```

The paper runs seed 0 (`KALEIDO_SEED` unset). The seed rows of the appendix set `KALEIDO_SEED=42` or `1` for both stages and pass the same
seed to `scripts/main/s2.sh`.

To score another system's sections, see [opensocial_bench/README.md](opensocial_bench/README.md).

## 5. Downstream tasks

```bash
bash tasks/video2reaction/run.sh runs/v2r    # -> runs/v2r/score.txt
bash tasks/wildscope/run.sh runs/ws full     # -> runs/ws/gen_s1w_full.json
bash tasks/mfllm_weibo/run.sh runs/mf        # -> runs/mf/s2/gen/<event>.csv
```

Video2Reaction is scored locally with the dataset's three open labelers. WildSCOPE and MF-LLM Weibo are scored with their papers'
gpt-4o-mini protocols; these calls are paid and run only with an explicit spend cap. The MF-LLM labeling also labels the real reposts of
each event on its first run (`runs/mf/real_labels/`, shared by later runs):

```bash
python tasks/wildscope/ws_run.py score --run runs/ws --split full --tags s1w --max-usd <cap>
python tasks/wildscope/ws_run.py eval --run runs/ws --split full --tags s1w

MF_MAX_USD=<cap> MF_SPEND=runs/mf/api_spend.json python tasks/mfllm_weibo/label_capped.py \
  third_party/mf_llm/mf_llm/evaluate/evaluate_gpt_batch.py --model gpt-4o-mini-2024-07-18 --workers 12 --run runs/mf/s2
python third_party/mf_llm/mf_llm/evaluate/metrics.py --run runs/mf/s2 --table runs/mf/table.md
```
