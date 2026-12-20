# Machine settings, sourced by every script (copy to env.sh and edit). Nothing else in the repo names a machine path.
export KALEIDO_PY=python                       # client environment (requirements.txt)
# vLLM 0.30 must be on PATH for scripts/serve.sh (its own environment is fine):
# export PATH=/path/to/vllm-env/bin:$PATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
# caches of vLLM / triton / flashinfer (put them on a disk with room and inodes):
# export VLLM_CACHE_ROOT=... TRITON_CACHE_DIR=... TORCHINDUCTOR_CACHE_DIR=... FLASHINFER_WORKSPACE_BASE=...
# export OPENAI_API_KEY=...                   # only for the paid scoring of WildSCOPE and MF-LLM Weibo
