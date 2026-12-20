"""The input domain of a run (env KALEIDO_DOMAIN). The main experiment is `video` (short videos of OpenSocial-Bench); the downstream tasks use
movie_clip (Video2Reaction), reddit (WildSCOPE) and weibo (MF-LLM Weibo). A domain module in kaleido/domains/ may define:
  install(C)       replace the stimulus hooks of kaleido.s1.common (meta, overview, transcript, clips, stim, card_text) for its inputs
  WORDING          [(old, new), ...] text replacements applied to the source of the modules in REWORD (prompt wording, e.g. video -> post)
  REWORD           module names (kaleido.s1.page, ...) that get WORDING (scripts run as python -m kaleido.s1.<name>, so they are modules too)
  PATCH            {module name: [(old, new), ...]} exact replacements (each old string must occur exactly once)
  DROP_TOOLS       agent tool names the domain does not offer (watch: nothing to look at; search: no as-of sources)
  page_head(v, default), like_tag(v, r, default), keep(v, part, texts, default)   hooks of the base-model sampler (kaleido/s1/parts.py)
  KPA_PROMPTS      module with KP_SYS, KP_USER, MT_SYS, MT_USER (and KP_RES) for the key point analysis (default kaleido.s1.kpa_prompts)
Unset hooks keep the main experiment's behaviour."""
import importlib, os
NAME = os.environ.get("KALEIDO_DOMAIN", "video")
D = importlib.import_module(f"kaleido.domains.{NAME}")
DROP_TOOLS = set(getattr(D, "DROP_TOOLS", ()))
def rewrite(fullname, src):
    for a, b in getattr(D, "PATCH", {}).get(fullname, []):
        assert src.count(a) == 1, f"{NAME}: patch for {fullname} matches {src.count(a)} times: {a[:80]}"
        src = src.replace(a, b)
    if fullname in getattr(D, "REWORD", ()):
        for a, b in getattr(D, "WORDING", []): src = src.replace(a, b)
    return src
def tools(ts): return [t for t in ts if t.name not in DROP_TOOLS]
def hook(name, default):
    """the domain's hook `name` bound to the default implementation (hooks take default as their last argument)"""
    f = getattr(D, name, None)
    return (lambda *a: f(*a, default)) if f else default
