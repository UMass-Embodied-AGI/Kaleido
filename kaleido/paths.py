"""Every data and model path, relative to the repo (GETTING_STARTED.md says how to fill data/ and models/)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODELS, DATA, CACHE = ROOT / "models", ROOT / "data", ROOT / "cache"
# ---- models
GEMMA_BASE, GEMMA_IT = MODELS / "gemma-4-12B", MODELS / "gemma-4-12B-it"
EMBED_MODEL = MODELS / "Qwen3-Embedding-0.6B"
# ---- OpenSocial-Bench (main experiment)
BENCH_DATA = DATA / "opensocial_bench"
BUNDLES = BENCH_DATA / "bundles"          # <vid>.json: stimulus (platform, creator, caption, posted, duration, segments), category
VIDEO_PRE = BENCH_DATA / "video_pre"      # <vid>/frames/%05d.jpg (2 fps), audio.wav (16 kHz mono), asr.json (Whisper)
EXEMPLARS = DATA / "exemplars"     # writer exemplars of S2: videos posted before the targets, with their comments (dataset layout)
# ---- as-of outside knowledge for the agents' search tool (optional; without it search answers "not available")
ASOF = DATA / "asof_search"
WIKI_INDEX, WIKI_DB, HTTP_CACHE = ASOF / "wiki_index", ASOF / "wiki_db", ASOF / "http_cache.jsonl"
# ---- downstream tasks
V2R = DATA / "video2reaction"; WILDSCOPE = DATA / "wildscope"; MF_WEIBO = DATA / "mfllm_weibo"
THIRD_PARTY = ROOT / "third_party"; MF_LLM = THIRD_PARTY / "mf_llm"; PLURALEVAL = THIRD_PARTY / "pluraleval"
