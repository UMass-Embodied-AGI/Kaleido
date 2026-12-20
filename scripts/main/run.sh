#!/bin/bash
# Main experiment end to end on one node: generation servers -> S1 -> S2 -> scoring servers -> OpenSocial-Bench.
#   bash scripts/main/run.sh <run dir> <vids csv | file> [config configs/b200x4.sh]
# Outputs: <run>/s1 (perspective induction), <run>/s2/sections.jsonl (the simulated sections), <run>/bench/report.md.
# Every step resumes from what exists. Bench inputs: data/opensocial_bench/bench_view (python -m opensocial_bench.make_view data/opensocial_bench data/opensocial_bench/bench_view).
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd $R; [ -f env.sh ] && source env.sh
O=$1; VIDS=$2; CFG=${3:-configs/b200x4.sh}; source $CFG; U=$O/servers; mkdir -p $O
export KALEIDO_DOMAIN=video KALEIDO_EMB_GPU=$EMB_GPU KALEIDO_IT_URLS=@$U/urls_it.txt KALEIDO_TOOL_URLS=@$U/urls_gemma_tool.txt KALEIDO_BASE_URLS=@$U/urls_gemma_base.txt
if [ ! -f $O/s2/sections_likes.jsonl ]; then
  bash scripts/serve.sh start $CFG gen $U
  trap "bash scripts/serve.sh stop $U" EXIT
  bash scripts/s1.sh $O/s1 $VIDS
  bash scripts/main/s2.sh $O/s1 $O/s2 0
  bash scripts/serve.sh stop $U; trap - EXIT
fi
if [ ! -f $O/bench/report.md ]; then
  bash scripts/serve.sh start $CFG score $U; trap "bash scripts/serve.sh stop $U" EXIT
  BENCH_GPU=$BENCH_GPU bash opensocial_bench/bench.sh $U data/opensocial_bench/bench_view ${BENCH_CACHE:-cache/bench} $O/bench kaleido=$O/s2/sections.jsonl
fi
