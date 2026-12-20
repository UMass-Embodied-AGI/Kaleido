#!/bin/bash
# Start the vLLM servers of one phase on this node and write their url lists; stop them again.
#   bash scripts/serve.sh start <config> <phase> <url dir>    phase: gen | score | label (the SERVERS_<phase> list of the config)
#   bash scripts/serve.sh stop <url dir>
# A config (configs/b200x4.sh, b200x8.sh) lists servers as role:gpu:memory-share; roles are defined below. Every server listens on
# 127.0.0.1:<port> (ports from $PORT0, default 8100) and its url goes to <url dir>/urls_<role>.txt (+ urls_it.txt for tool servers),
# which the pipeline reads as @file url specs. The script returns once every server answers /health.
# Needs `vllm` on PATH (vLLM 0.30; env.sh). Machine settings (caches, CUDA) come from env.sh.
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); [ -f $R/env.sh ] && source $R/env.sh
M=$R/models
args() {   # role -> vllm serve arguments (model, served name, limits)
  case $1 in
    gemma_tool) echo "$M/gemma-4-12B-it --served-model-name google/gemma-4-12B-it --max-model-len 65536 --max-num-seqs 128 --limit-mm-per-prompt {\"image\":160,\"audio\":8} --allowed-local-media-path $R --enable-auto-tool-choice --tool-call-parser gemma4";;
    gemma_base) echo "$M/gemma-4-12B --served-model-name gemma-base --max-model-len 32768 --max-num-seqs 256 --limit-mm-per-prompt {\"image\":30,\"audio\":0}";;
    judge27b) echo "$M/Qwen3.8-27B-FP8 --served-model-name Qwen/Qwen3.8-27B-FP8 --max-model-len 32768 --max-num-seqs 128";;
    jury_gptoss20) echo "$M/gpt-oss-20b --served-model-name gptoss20 --max-model-len 32768 --max-num-seqs 128";;
    jury_qwen9) echo "$M/Qwen3.5-9B --served-model-name qwen9 --max-model-len 32768 --max-num-seqs 128";;
    jury_llama8) echo "$M/Llama-3.1-8B-Instruct --served-model-name llama8 --max-model-len 32768 --max-num-seqs 128";;
    lab_llama) echo "$M/Llama-3.1-8B-Instruct --served-model-name meta-llama/Llama-3.1-8B-Instruct --max-model-len 4096 --max-num-seqs 256";;
    lab_qwen14) echo "$M/Qwen2.5-14B-Instruct --served-model-name Qwen/Qwen2.5-14B-Instruct --max-model-len 4096 --max-num-seqs 256";;
    lab_r1) echo "$M/DeepSeek-R1-Distill-Qwen-7B --served-model-name deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --max-model-len 4096 --max-num-seqs 256";;
    *) echo "unknown role $1" >&2; exit 1;;
  esac; }
health() { curl -sf -m 4 http://127.0.0.1:$1/health > /dev/null; }
if [ $1 = stop ]; then U=$2; [ -f $U/pids ] || exit 0
  while read pid; do kill -TERM -- -$pid 2>/dev/null || kill -TERM $pid 2>/dev/null || true; done < $U/pids; sleep 20
  while read pid; do kill -KILL -- -$pid 2>/dev/null || true; done < $U/pids; rm -f $U/pids $U/pid_* $U/urls_*.txt; echo "stopped"; exit 0; fi
CFG=$2; PH=$3; U=$4; source $CFG; mkdir -p $U/logs; LIST=SERVERS_$PH; P=${PORT0:-8100}; specs=()
for s in ${!LIST}; do   # assign a free port to every server first
  while health $P || (exec 3<>/dev/tcp/127.0.0.1/$P) 2>/dev/null; do P=$((P + 1)); done; specs+=("$s:$P"); P=$((P + 1)); done
launch() {   # role gpu util port
  CUDA_VISIBLE_DEVICES=$2 setsid nohup vllm serve $(args $1) --enable-prefix-caching --host 127.0.0.1 --port $4 --gpu-memory-utilization $3 > $U/logs/$1-$2-$4.log 2>&1 < /dev/null &
  echo $! >> $U/pids; echo $! > $U/pid_$4; echo "http://127.0.0.1:$4/v1" >> $U/urls_$1.txt; case $1 in *_tool) echo "http://127.0.0.1:$4/v1" >> $U/urls_it.txt;; esac; echo "$1 on GPU $2 at :$4 ($3)"; }
wait_up() {   # until /health answers; fails at once when the server process has exited, or after 20 min
  local n=0; until health $1; do n=$((n + 1))
    if [ -f $U/pid_$1 ] && ! kill -0 $(cat $U/pid_$1) 2>/dev/null; then echo "server :$1 exited, see $(ls $U/logs/*-$1.log)" >&2; tail -n 3 $U/logs/*-$1.log >&2; return 1; fi
    [ $n -gt 120 ] && { echo "server :$1 not up after 20 min, see $U/logs" >&2; return 1; }; sleep 10; done; }
# GPUs start in parallel; the servers of one GPU start one after another (parallel memory profiling on one GPU fails)
for g in $(printf "%s\n" "${specs[@]}" | cut -d: -f2 | sort -un); do
  ( for s in "${specs[@]}"; do IFS=: read role gpu util port <<< "$s"; [ $gpu = $g ] || continue; launch $role $gpu $util $port; wait_up $port || exit 1; done ) &
done; wait
for s in "${specs[@]}"; do wait_up ${s##*:} || exit 1; done
echo "all servers up ($PH): $(ls $U/urls_*.txt | xargs -n1 basename | tr '\n' ' ')"
