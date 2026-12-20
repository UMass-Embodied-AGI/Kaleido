#!/bin/bash
# Stage II, population simulation on a Stage I run: the selected readings are the viewer groups; 6 arrival bins with the arrival shares of
# the exemplar videos' top-level comments; Gemma base writes one comment per writer on the exemplar page with the transcript and the group's
# focus and reading; Gemma-it readers give likes and post intent; first 20 by likes with a text dedupe.
#   bash scripts/main/s2.sh <S1 dir> <out dir> [seed 0]     env KALEIDO_IT_URLS, KALEIDO_BASE_URLS, KALEIDO_EMB_GPU
#   out: <out>/sections.jsonl (first 20 after the dedupe, the bench input), <out>/sections_likes.jsonl (plain like order)
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd $R; [ -f env.sh ] && source env.sh; P=${KALEIDO_PY:-python}
: "${KALEIDO_IT_URLS:?}" "${KALEIDO_BASE_URLS:?}"
S1=$1; O=$2; SEED=${3:-0}; mkdir -p $O; cp $S1/vids.txt $O/vids.txt; VIDS=$(cat $O/vids.txt)
GPU() { flock $O/.emb.lock env CUDA_VISIBLE_DEVICES=${KALEIDO_EMB_GPU:-0} "$@"; }
[ -f $O/ex/exemplars.json ] || GPU $P -m kaleido.s2.exemplars $O/ex $S1/k200 $O/vids.txt 10 20 > $O/ex.log 2>&1 || { echo "exemplars failed, see $O/ex.log"; exit 1; }
[ -f $O/sections.jsonl ] || $P -m kaleido.s2.world --out $O --lm $KALEIDO_IT_URLS --base $KALEIDO_BASE_URLS \
  --exemplars $O/ex --prep $S1/k200 --state $S1/state --reactions $S1/tree.json --seed $SEED --vids $VIDS > $O/world.log 2>&1 || { echo "world failed, see $O/world.log"; exit 1; }
tail -n 1 $O/world.log
[ -f $O/sections_likes.jsonl ] || { GPU $P -m kaleido.s2.dedupe $O > $O/dedupe.log 2>&1 || { echo "dedupe failed, see $O/dedupe.log"; exit 1; }; tail -n 1 $O/dedupe.log; }
