#!/bin/bash
# MF-LLM Weibo (NeurIPS'25), the Kaleido row of the paper (Gemma-4-12B): Chinese S1 on each of the 20 test events (weibo domain: the post + the first 48
# reposts; Weibo repost page; plain reposts counted apart) -> S2 over the steps of 16 reposters (MF-LLM's protocol: agents 1-48 copy the real
# reposts, 49.. are simulated) -> <run>/s2/gen/<event>.csv in run_mf_batch's format. Labeling is paid (gpt-4o-mini), so it is a separate step:
#   MF_MAX_USD=<cap> MF_SPEND=<run>/api_spend.json python tasks/mfllm_weibo/label_capped.py third_party/mf_llm/mf_llm/evaluate/evaluate_gpt_batch.py \
#     --model gpt-4o-mini-2024-07-18 --real_labels data/mfllm_weibo/real_labels --workers 12 --run <run>/s2
#   python third_party/mf_llm/mf_llm/evaluate/metrics.py --run <run>/s2 --table <run>/table.md
#   bash tasks/mfllm_weibo/run.sh <run dir> [config configs/b200x4.sh]
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd $R; [ -f env.sh ] && source env.sh; P=${KALEIDO_PY:-python}
O=$1; CFG=${2:-configs/b200x4.sh}; source $CFG; U=$O/servers; mkdir -p $O
export KALEIDO_DOMAIN=weibo KALEIDO_MF_RUN=$O KALEIDO_EXTRA_BUNDLES=$O/bundles KALEIDO_EMB_GPU=$EMB_GPU KALEIDO_IT_CONC=400 KALEIDO_BASE_CONC=600
# N0 = the prior weight of the S1 shares (fitted on 10 train events)
export KALEIDO_IT_MODEL=google/gemma-4-12B-it KALEIDO_BASE_MODEL=gemma-base KALEIDO_LM_TAG=gem KALEIDO_MATCH_BATCH=40; N0=16
export KALEIDO_IT_URLS=@$U/urls_it.txt KALEIDO_TOOL_URLS=@$U/urls_gemma_tool.txt KALEIDO_BASE_URLS=@$U/urls_gemma_base.txt
[ -f $O/events.json ] || $P tasks/mfllm_weibo/prep.py $O
if [ $(ls $O/s2/gen 2>/dev/null | grep -c csv || true) -lt 20 ]; then
  bash scripts/serve.sh start $CFG gen $U; trap "bash scripts/serve.sh stop $U" EXIT
  bash scripts/s1.sh $O $O/vids.txt
  G="--out $O/s2 --lm $KALEIDO_IT_URLS --it-model $KALEIDO_IT_MODEL --base $KALEIDO_BASE_URLS --base-model $KALEIDO_BASE_MODEL --bo 8 --delta .15 --n0 $N0 --match-batch $KALEIDO_MATCH_BATCH"
  $P tasks/mfllm_weibo/s2.py s1from --s1-run $O $G > $O/s1from.log 2>&1; tail -n 1 $O/s1from.log
  $P tasks/mfllm_weibo/s2.py s2 $G > $O/s2.log 2>&1; tail -n 1 $O/s2.log
fi
echo "generations: $O/s2/gen ($(ls $O/s2/gen | grep -c csv) events); labels and metrics: see the header of this script"
