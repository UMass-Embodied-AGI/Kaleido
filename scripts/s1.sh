#!/bin/bash
# S1 perspective induction on any domain (KALEIDO_DOMAIN). Each step is skipped when its output exists, so a stopped run resumes.
#   card      kaleido.s1.card_final -> kaleido.s1.background (video domain only; the other tasks write <out>/state themselves)
#   list      kaleido.s1.react_agent: tool-calling agent -> agent/reactions.json
#   sample    kaleido.s1.parts: base model, PARTS independent parts x PER comments, residue filter
#   KPA       kaleido.s1.kpa per part; embeddings of leaves, probes and readings (GPU $KALEIDO_EMB_GPU)
#   tree      kaleido.s1.tree_agent: big loop over the parts + agent small loop -> k200/ (S2 input), tree.json
#   readout   kaleido.s1.readout -> draws_200.json (first K = the K-comment S1 sample)
#   bash scripts/s1.sh <out dir> <vids csv | file>
#   env KALEIDO_IT_URLS, KALEIDO_TOOL_URLS, KALEIDO_BASE_URLS (url specs, e.g. @<url dir>/urls_it.txt), KALEIDO_EMB_GPU, PARTS (5), PER (400)
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $R; [ -f env.sh ] && source env.sh; P=${KALEIDO_PY:-python}
: "${KALEIDO_IT_URLS:?}" "${KALEIDO_TOOL_URLS:?}" "${KALEIDO_BASE_URLS:?}"
O=$1; VIDS=$2; [ -f "$VIDS" ] && VIDS=$(tr -d '\n ' < $VIDS); SD=$O/state; A=$O/kpa; N=${PARTS:-5}; mkdir -p $SD $A/samples; echo -n $VIDS > $O/vids.txt
UO=$KALEIDO_IT_URLS; UT=$KALEIDO_TOOL_URLS; UB=$KALEIDO_BASE_URLS; MODES=$(seq -f "p%g" -s, 1 $N); NV=$(tr , '\n' <<< $VIDS | grep -c .)
log() { echo "$(date +%H:%M) $(basename $O) $*"; }
GPU() { flock $O/.emb.lock env CUDA_VISIBLE_DEVICES=${KALEIDO_EMB_GPU:-0} "$@"; }
if [ "${KALEIDO_DOMAIN:-video}" = video ] && [ $(ls $SD | grep -c json || true) -lt $NV ]; then
  $P -m kaleido.s1.card_final --state $O/state_card --lm $UO --max-soft 560 --vids $VIDS > $O/card.log 2>&1 || { log "card failed, see $O/card.log"; exit 1; }; log "card $(tail -n 1 $O/card.log | cut -c1-80)"
  $P -m kaleido.s1.background --state-in $O/state_card --state-out $SD --lm $UO --vids $VIDS > $O/background.log 2>&1 || { log "background failed, see $O/background.log"; exit 1; }; log "background $(tail -n 1 $O/background.log | cut -c1-80)"
fi
need() { [ -e "$1" ] || { log "step failed: $1 missing, see $2"; exit 1; }; }
for v in ${VIDS//,/ }; do [ -f $SD/$v.json ] || { log "no state for $v (card step)"; exit 1; }; done
[ -f $O/agent/reactions.json ] || { $P -m kaleido.s1.react_agent --state $SD --out $O/agent --urls $UT --vids $O/vids.txt --conc ${AGENT_CONC:-64} 2>&1 | grep -v LMERR > $O/agent.log || true; log "agent $(tail -n 1 $O/agent.log | cut -c1-80)"; }; need $O/agent/reactions.json $O/agent.log
[ -f $A/samples/pool.json ] || { $P -m kaleido.s1.parts --state $SD --out $A/samples --base $UB --lm $UO --vids $VIDS --parts $N --per ${PER:-400} 2>&1 | grep -v -E "^ERR|BASEERR" > $A/parts.log || true; log "$(grep '^part' $A/parts.log | tail -n 1 | cut -c1-100)"; }; need $A/samples/pool.json $A/parts.log
for m in ${MODES//,/ }; do [ -f $A/samples/kpa_$m.json ] || { $P -m kaleido.s1.kpa --lm $UO --modes $m --out $A/samples --vids $VIDS 2>&1 | grep -v LMERR > $A/kpa_$m.log || true; } & done; wait; log "kpa $(tail -q -n 1 $A/kpa_p*.log | cut -c1-70 | tr '\n' ' ')"
for m in ${MODES//,/ }; do need $A/samples/kpa_$m.json $A/kpa_$m.log; done
[ -f $O/leaf_emb.npz ] || { GPU $P -m kaleido.s1.reactions embed --run $O --vids $VIDS > $O/emb_leaf.log 2>&1 || true; tail -n 1 $O/emb_leaf.log; }
[ -f $A/probes_emb.npz ] || { GPU $P -m kaleido.s1.embed_probes $A > $O/emb_probes.log 2>&1 || true; tail -n 1 $O/emb_probes.log; }
[ -f $A/points_emb.npz ] || { GPU $P -m kaleido.s1.embed_points $O > $O/emb_points.log 2>&1 || true; tail -n 1 $O/emb_points.log; }
for f in $O/leaf_emb.npz $A/probes_emb.npz $A/points_emb.npz; do [ -f $f ] || { log "missing $f, see $O/emb_*.log"; exit 1; }; done
[ -f $O/k200/$(cut -d, -f1 <<< $VIDS).json ] || { $P -m kaleido.s1.tree_agent --run $O --lm $UO --tool-urls $UT --vids $VIDS --parts $N 2>&1 | grep -v -E "^ERR|LMERR" > $O/tree.log || true; log "$(grep -E "TREE_DONE|Traceback" $O/tree.log | tail -n 1 | cut -c1-100)"; }; need $O/tree.json $O/tree.log
[ -f $O/draws_200.json ] || { $P -m kaleido.s1.readout --run $O --lm $UO --vids $VIDS --parts $N 2>&1 | grep -v -E "^ERR|LMERR" > $O/readout.log || true; log "$(tail -n 1 $O/readout.log | cut -c1-100)"; }
[ -f $O/draws_200.json ] && log "S1 done" || { log "S1 incomplete, see the logs in $O"; exit 1; }
