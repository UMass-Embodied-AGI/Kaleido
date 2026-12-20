#!/bin/bash
# OpenSocial-Bench scoring (see opensocial_bench/README.md): ED, MAUVE, Style, Coverage (jury), R-Prec Gap, CLIPScore Gap of each system's sections.
#   bash opensocial_bench/bench.sh <url dir> <view dir> <cache dir> <out dir> NAME=<sections.jsonl> [NAME=...]
#   <url dir>: the score-phase servers of scripts/serve.sh: the jury, and the 27B judge that clusters each video's real comments into
#   reactions (once per video; the clusters are cached in <cache dir>/react, later runs only need the jury).
#   <view dir>: output of python -m opensocial_bench.make_view. env BENCH_GPU: GPU of the embedding and CLIP stages.
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $R; [ -f env.sh ] && source env.sh; P=${KALEIDO_PY:-python}
U=$1; V=$2; C=$3; O=$4; shift 4; SYS=(); for s in "$@"; do SYS+=(--system "$s"); done; mkdir -p $C $O
export OSB_JUDGE_URL=$(head -n 1 $U/urls_judge27b.txt 2>/dev/null || echo http://unused/v1) OSB_JUDGE_MODEL=Qwen/Qwen3.8-27B-FP8
export OSB_JURY="gptoss20=$(head -n 1 $U/urls_jury_gptoss20.txt),qwen9=$(head -n 1 $U/urls_jury_qwen9.txt),llama8=$(head -n 1 $U/urls_jury_llama8.txt)"
CUDA_VISIBLE_DEVICES=${BENCH_GPU:-0} $P -m opensocial_bench.run_bench --stages embed,video,react --root $V --split $V/split.json --cache-dir $C --out $O "${SYS[@]}"
PYTHONPATH=${OSB_SCORE_PYTHONPATH:-} NPROC=${NPROC:-16} OMP_NUM_THREADS=2 $P -m opensocial_bench.run_bench --stages score --root $V --split $V/split.json --cache-dir $C --out $O "${SYS[@]}"
echo "report: $O/report.md"
