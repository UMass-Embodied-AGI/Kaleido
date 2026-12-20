"""Settings that are not paths; every path comes from kaleido/paths.py and is re-exported here (CF.X)."""
import os
from kaleido.paths import *   # noqa: F401,F403
from kaleido import paths as _P
EMBED_MODEL = str(_P.EMBED_MODEL)   # Qwen3-Embedding-0.6B
LM_MODEL = os.environ.get("KALEIDO_IT_MODEL", "google/gemma-4-12B-it")   # served name of the instruction model (vLLM)
BASE_MODEL = os.environ.get("KALEIDO_BASE_MODEL", "gemma-base")           # served name of the base model
LM_TAG = os.environ.get("KALEIDO_LM_TAG", "g12")
