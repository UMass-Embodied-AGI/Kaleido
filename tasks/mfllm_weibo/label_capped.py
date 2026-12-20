"""MF-LLM's evaluate_gpt_batch.py (unchanged, third_party/mf_llm) with a spend meter shared by all its worker processes (it uses
multiprocessing.Pool, so a per-process counter does not cap the run): every chat.completions.create adds its usage at the gpt-4o-mini list price
($0.15 / M input, $0.60 / M output) to the json file $MF_SPEND under an exclusive file lock; once the total reaches $MF_MAX_USD every process stops.
python tasks/mfllm_weibo/label_capped.py third_party/mf_llm/mf_llm/evaluate/evaluate_gpt_batch.py [its args]   env MF_MAX_USD, MF_SPEND, OPENAI_API_KEY"""
import fcntl, json, os, runpy, sys
from openai.resources.chat.completions import Completions
CAP = float(os.environ["MF_MAX_USD"]); OUT = os.environ["MF_SPEND"]; LOCK = OUT + ".lock"
def update(dcalls=0, din=0, dout=0):
    with open(LOCK, "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try: S = json.load(open(OUT))
        except Exception: S = {"calls": 0, "in": 0, "out": 0, "usd": 0.0}
        S["calls"] += dcalls; S["in"] += din; S["out"] += dout; S["usd"] = S["in"] * .15e-6 + S["out"] * .6e-6
        if dcalls: json.dump(S, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
        fcntl.flock(lk, fcntl.LOCK_UN)
    return S
orig = Completions.create
def create(self, *a, **k):
    if update()["usd"] >= CAP: print(f"SPEND CAP {CAP} reached, stop", flush=True); os._exit(3)
    r = orig(self, *a, **k); u = getattr(r, "usage", None)
    S = update(1, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)
    if S["usd"] >= CAP: print(f"SPEND CAP {CAP} reached after {S['calls']} calls, stop", flush=True); os._exit(3)
    return r
Completions.create = create
script = sys.argv[1]; sys.argv = sys.argv[1:]
try: runpy.run_path(script, run_name="__main__")
finally: print("SPEND", json.dumps(update()), flush=True)
