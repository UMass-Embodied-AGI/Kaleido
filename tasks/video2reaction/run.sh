#!/bin/bash
# Video2Reaction (ECCV'26), the Kaleido row of the paper (Gemma-4-12B): S1 on each clip (16 key frames + description) -> the first 100 read-out comments ->
# writer -> the dataset's 3-LLM labeling -> the paper's metrics (raw). Steps resume from what exists.
#   bash tasks/video2reaction/run.sh <run dir> [vids file: data/video2reaction/work/vids_test.txt] [config configs/b200x4.sh]
# Data: python tasks/video2reaction/prep.py (once). Output: <run>/pred.json (clip distributions), <run>/score.txt.
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd $R; [ -f env.sh ] && source env.sh; P=${KALEIDO_PY:-python}
O=$1; VF=${2:-data/video2reaction/work/vids_test.txt}; CFG=${3:-configs/b200x4.sh}; source $CFG; U=$O/servers; mkdir -p $O
export KALEIDO_DOMAIN=movie_clip KALEIDO_V2R_WORK=${KALEIDO_V2R_WORK:-$R/data/video2reaction/work} KALEIDO_EMB_GPU=$EMB_GPU
export KALEIDO_EXTRA_BUNDLES=$KALEIDO_V2R_WORK/bundles; VIDS=$(tr -d '\n ' < $VF)
export KALEIDO_IT_URLS=@$U/urls_it.txt KALEIDO_TOOL_URLS=@$U/urls_gemma_tool.txt KALEIDO_BASE_URLS=@$U/urls_gemma_base.txt
if [ ! -s $O/v2r_write.jsonl ]; then
  bash scripts/serve.sh start $CFG gen $U; trap "bash scripts/serve.sh stop $U" EXIT
  $P tasks/video2reaction/card.py --state $O/state --lm $KALEIDO_IT_URLS --vids $VIDS > $O/card.log 2>&1; tail -n 1 $O/card.log
  bash scripts/s1.sh $O $VIDS
  $P tasks/video2reaction/draws.py $O
  $P tasks/video2reaction/write.py $O/v2r_draw.jsonl $O/state $KALEIDO_IT_URLS $O/v2r_write.jsonl 2>&1 | grep -v LMERR | tail -n 1
  bash scripts/serve.sh stop $U; trap - EXIT
fi
if [ ! -s $O/pred.json ]; then
  bash scripts/serve.sh start $CFG label $U; trap "bash scripts/serve.sh stop $U" EXIT
  $P tasks/video2reaction/label.py --sections $O/v2r_write.jsonl --out $O/pred.json --urls $U 2>&1 | grep -v "^ERR" | tail -n 1
  bash scripts/serve.sh stop $U; trap - EXIT
fi
$P tasks/video2reaction/score.py kaleido=$O/pred.json | tee $O/score.txt
