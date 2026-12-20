#!/bin/bash
# WildSCOPE (ACL'26), the Kaleido row of the paper: S1 on each Reddit post (reddit domain: no watch tool, post / commenter wording) -> the 10
# top readings with their nearest simulated comments -> writer -> 10 replies per thread. Scoring is paid (gpt-4o-mini), so it is a separate,
# explicit step:   python tasks/wildscope/ws_run.py score --run <run dir> --split full --tags s1w --max-usd <cap>; then ws_run.py eval
#   bash tasks/wildscope/run.sh <run dir> [split full] [config configs/b200x4.sh]
# Data: data/wildscope (GETTING_STARTED.md; the split files data/wildscope/<split>/). Output: <run>/gen_s1w_<split>.json.
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd $R; [ -f env.sh ] && source env.sh; P=${KALEIDO_PY:-python}
O=$1; SPLIT=${2:-full}; CFG=${3:-configs/b200x4.sh}; source $CFG; U=$O/servers; mkdir -p $O
export KALEIDO_DOMAIN=reddit KALEIDO_WS_RUN=$O KALEIDO_EXTRA_BUNDLES=$O/bundles KALEIDO_EMB_GPU=$EMB_GPU
export KALEIDO_IT_URLS=@$U/urls_it.txt KALEIDO_TOOL_URLS=@$U/urls_gemma_tool.txt KALEIDO_BASE_URLS=@$U/urls_gemma_base.txt
[ -f $O/posts.json ] || $P tasks/wildscope/prep.py $O $SPLIT
if [ ! -s $O/gen_s1w_$SPLIT.json ]; then
  bash scripts/serve.sh start $CFG gen $U; trap "bash scripts/serve.sh stop $U" EXIT
  bash scripts/s1.sh $O $O/vids.txt
  $P tasks/wildscope/raw.py $O
  $P tasks/wildscope/write.py $O $KALEIDO_IT_URLS 2>&1 | grep -v -E "Warn|LMERR" | tail -n 1
fi
echo "generations: $O/gen_s1w_$SPLIT.json (score: python tasks/wildscope/ws_run.py score --run $O --split $SPLIT --tags s1w --max-usd <cap>)"
