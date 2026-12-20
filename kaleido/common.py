"""Shared helpers: JSON extraction and salvage, unit vectors, the embedding model (Qwen3-Embedding-0.6B), stimulus bundles."""
import asyncio, json, re, sys
import numpy as np
from kaleido import config as CF
def extract_json(raw):
    """first JSON object/array in a completion, tolerating fences and prose"""
    raw = raw.strip(); fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fence: raw = fence.group(1).strip()
    cands = [(raw.find(c), c) for c in "[{" if raw.find(c) >= 0]
    if cands:
        start, op = min(cands); cl = "]" if op == "[" else "}"; depth, in_str, esc, last = 0, False, False, -1
        for i in range(start, len(raw)):
            c = raw[i]
            if in_str:
                if esc: esc = False
                elif c == "\\": esc = True
                elif c == '"': in_str = False
            elif c == '"': in_str = True
            elif c in "[{": depth += 1
            elif c in "]}":
                depth -= 1
                if depth == 1 and op == "[": last = i
                if depth == 0 and c == cl: return json.loads(raw[start:i + 1], strict=False)
        if op == "[" and last > start: return json.loads(raw[start:last + 1] + "]", strict=False)
    return json.loads(raw, strict=False)
def nosur(x):
    """x with lone UTF-16 surrogates (which a model can emit and UTF-8 cannot encode) replaced by U+FFFD, through lists and dicts"""
    if isinstance(x, str): return x.encode("utf-16", "surrogatepass").decode("utf-16", "replace") if any(0xD800 <= ord(c) <= 0xDFFF for c in x) else x
    if isinstance(x, list): return [nosur(y) for y in x]
    if isinstance(x, dict): return {nosur(k): nosur(v) for k, v in x.items()}
    return x
def safe_json(raw):
    try: return extract_json(raw or "")
    except Exception: return None
def unit(x):
    x = np.asarray(x, dtype=np.float32); return x / np.linalg.norm(x, axis=1, keepdims=True)
_EMB = {}
def embed(texts, batch=64, max_length=64):
    """Qwen3-Embedding-0.6B, last-token pooling, L2-normalised (GPU if available)"""
    import torch
    from transformers import AutoModel, AutoTokenizer
    if "m" not in _EMB:
        dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(8)
        _EMB.update(tok=AutoTokenizer.from_pretrained(CF.EMBED_MODEL, padding_side="left"), m=AutoModel.from_pretrained(CF.EMBED_MODEL, dtype=torch.float32).eval().to(dev), dev=dev)
    out = []
    for i in range(0, len(texts), batch):
        b = _EMB["tok"](texts[i:i + batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(_EMB["dev"])
        with torch.no_grad(): h = _EMB["m"](**b).last_hidden_state[:, -1]
        out.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 1024), np.float32)
def bundle(v):
    """the video's stimulus bundle: data/opensocial_bench/bundles/<v>.json, or <KALEIDO_EXTRA_BUNDLES>/<v>.json (a downstream run writes its own)"""
    import os; from pathlib import Path
    p = CF.BUNDLES / f"{v}.json"
    if not p.exists() and os.environ.get("KALEIDO_EXTRA_BUNDLES"): p = Path(os.environ["KALEIDO_EXTRA_BUNDLES"]) / f"{v}.json"
    return json.load(open(p))
def salvage(text, keys):
    """complete items of a truncated JSON reply (max_tokens hit; 20261021: Qwen3.5-9B ignores 'up to K'): for every key, the items of its
    list (or the pairs of its object) that were fully written, decoded one by one; returns {} when nothing was recovered"""
    import re as _re
    dec, out, text = json.JSONDecoder(), {}, text or ""
    for k in keys:
        m = _re.search(r'"%s"\s*:\s*([\[{])' % _re.escape(k), text)
        if not m: continue
        pos, obj, its = m.end(), m.group(1) == "{", ({} if m.group(1) == "{" else [])
        while True:
            while pos < len(text) and text[pos] in " \t\r\n,": pos += 1
            if pos >= len(text) or text[pos] in "]}": break
            try:
                if obj:
                    key, pos = dec.raw_decode(text, pos); pos = text.index(":", pos) + 1
                    while text[pos] in " \t\r\n": pos += 1
                    val, pos = dec.raw_decode(text, pos); its[key] = val
                else: val, pos = dec.raw_decode(text, pos); its.append(val)
            except (ValueError, IndexError): break
        if its: out[k] = its
    return out
