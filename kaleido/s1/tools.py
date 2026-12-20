"""As-of knowledge tools for the agent (strictly before the posting day): Urban Dictionary, Reddit via the Arctic Shift archive, Wikipedia
monthly dumps (page text fetched by HTTP byte range from dumps.wikimedia.org, no rate-limited API). All HTTP JSON responses are cached.
python -m kaleido.s1.tools build-wiki <YYYYMMDD,...>   (the title -> stream sqlite of each dump in data/asof_search/wiki_db, from its index file)
python -m kaleido.s1.tools wiki <YYYYMMDD> <title>    |   python -m kaleido.s1.tools slang <term> <YYYY-MM-DD>"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bz2, datetime, html, json, os, re, sqlite3, time, urllib.error, urllib.parse, urllib.request
from kaleido import config as CF
UA = {"User-Agent": "kaleido-research/1.0 (academic research on response simulation)"}
_CACHE = {}
def _load():
    if _CACHE or not CF.HTTP_CACHE.exists(): return
    for line in open(CF.HTTP_CACHE):
        try: k, v = json.loads(line); _CACHE[k] = v
        except Exception: pass
def get(url, spacing=3.0):
    """GET JSON with an on-disk cache, polite spacing and long back-off on 429"""
    _load()
    if url in _CACHE: return _CACHE[url]
    for a in range(7):
        time.sleep(spacing)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: out = json.load(r)
            _CACHE[url] = out; CF.HTTP_CACHE.parent.mkdir(parents=True, exist_ok=True)
            with open(CF.HTTP_CACHE, "a") as f: f.write(json.dumps([url, out]) + "\n")
            return out
        except urllib.error.HTTPError as e:
            if e.code not in (429, 422) or a == 6: raise
            time.sleep(int(e.headers.get("Retry-After") or 0) or 30 * (a + 1))
def wikiclean(t):
    t = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", t, flags=re.S); t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    for _ in range(4): t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S); t = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", "", t)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t); t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"'{2,}", "", t); t = re.sub(r"<[^>]+>", " ", t)
    return html.unescape(t)
# ---- Urban Dictionary: the 2 most up-voted definitions written before the posting day ----
def slang(term, asof):
    d = get("https://api.urbandictionary.com/v0/define?" + urllib.parse.urlencode({"term": term})).get("list", [])
    d = [x for x in d if x.get("written_on", "9999") < asof]; d.sort(key=lambda x: -(x.get("thumbs_up") or 0))
    return " | ".join(re.sub(r"[\[\]]", "", x["definition"])[:300] for x in d[:2]) if d else None
# ---- Reddit (Arctic Shift): posts of one subreddit in the 14 days before posting, filtered by keywords locally (full-text search times out) ----
def arctic(path, **p): return get("https://arctic-shift.photon-reddit.com/api" + path + "?" + urllib.parse.urlencode(p), spacing=2.0)
def reddit(subreddit, keywords, posted, days=14, n_posts=5, n_comments=15, pages=5):
    """up to `pages` x 100 posts of the 14 days before posting (the newest 100 covered only a day or two of a busy subreddit), ranked by
    how many distinct keyword words (>= 3 letters, not part of the subreddit name) a post contains; needs >= 2 such words (1 if only 1 given)"""
    subreddit = re.sub(r"^/?r/", "", subreddit.strip()); end = int(datetime.datetime.fromisoformat(posted).replace(tzinfo=datetime.timezone.utc).timestamp())
    toks = {w for k in keywords[:6] for w in re.findall(r"[a-z0-9']{3,}", k.lower()) if w not in subreddit.lower()}; need = min(2, len(toks))
    before, posts = end, []
    for _ in range(pages):
        xs = arctic("/posts/search", subreddit=subreddit, after=end - days * 86400, before=before, limit=100, sort="desc").get("data") or []
        posts += xs
        if len(xs) < 100: break
        before = min(int(x["created_utc"]) for x in xs)
    hit = lambda x: sum(w in (x.get("title", "") + " " + (x.get("selftext") or "")).lower() for w in toks)
    posts = [x for x in posts if toks and hit(x) >= need]; posts.sort(key=lambda x: (-hit(x), -(x.get("score") or 0))); lines = [f'post: {x["title"][:140]}' for x in posts[:n_posts]]
    if posts:
        c = arctic("/comments/search", link_id=posts[0]["id"], before=end, limit=100)
        lines += [f'comment: {y["body"][:160]}' for y in sorted(c.get("data") or [], key=lambda y: -(y.get("score") or 0))[:n_comments]]
    return lines
# ---- Wikipedia monthly dumps ----
DATES = ["20260401", "20260501", "20260601", "20260701", "20260801"]
def wurl(d): return f"https://dumps.wikimedia.org/enwiki/{d}/enwiki-{d}-pages-articles-multistream.xml.bz2"
def dump_for(posted):
    """last dump dated strictly before the posting day (YYYY-MM-DD)"""
    p = posted.replace("-", ""); ok = [d for d in DATES if d < p]; return ok[-1] if ok else None
def build_wiki(d):
    CF.WIKI_DB.mkdir(parents=True, exist_ok=True); path = CF.WIKI_DB / f"{d}.sqlite"
    if path.exists(): os.remove(path)
    con = sqlite3.connect(path); con.execute("PRAGMA journal_mode=OFF"); con.execute("PRAGMA synchronous=OFF")
    con.execute("CREATE TABLE p(title TEXT, lt TEXT, off INTEGER, pid INTEGER)"); rows, offs = [], set()
    with bz2.open(CF.WIKI_INDEX / f"enwiki-{d}-pages-articles-multistream-index.txt.bz2", "rt", encoding="utf-8") as f:
        for line in f:
            o, pid, t = line.rstrip("\n").split(":", 2); o = int(o); offs.add(o); rows.append((t, t.lower(), o, int(pid)))
            if len(rows) >= 200000: con.executemany("INSERT INTO p VALUES (?,?,?,?)", rows); rows = []
    con.executemany("INSERT INTO p VALUES (?,?,?,?)", rows)
    size = int(urllib.request.urlopen(urllib.request.Request(wurl(d), method="HEAD", headers=UA), timeout=60).headers["Content-Length"])
    so = sorted(offs); con.execute("CREATE TABLE b(off INTEGER PRIMARY KEY, nxt INTEGER)"); con.executemany("INSERT INTO b VALUES (?,?)", [(a, b) for a, b in zip(so, so[1:] + [size])])
    con.execute("CREATE INDEX it ON p(title)"); con.execute("CREATE INDEX il ON p(lt)"); con.commit(); con.close()
_CON = {}
def _fetch(d, off, nxt):
    for a in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(wurl(d), headers={**UA, "Range": f"bytes={off}-{nxt - 1}"}), timeout=60) as r: return bz2.decompress(r.read()).decode("utf-8")
        except urllib.error.HTTPError:
            if a == 4: raise
            time.sleep(10 * (a + 1))
def wiki_page(d, title, _depth=0):
    """(real title, wikitext) of an article in dump d (exact, then case-insensitive title; redirects followed), or None"""
    import threading; key = (d, threading.get_ident())   # one connection per thread (a shared one segfaulted under asyncio.to_thread)
    if key not in _CON: _CON[key] = sqlite3.connect(CF.WIKI_DB / f"{d}.sqlite", check_same_thread=False)
    c = _CON[key]; t = title.strip().replace("_", " "); t = t[0].upper() + t[1:] if t else t
    r = c.execute("SELECT title, off FROM p WHERE title=?", (t,)).fetchone() or c.execute("SELECT title, off FROM p WHERE lt=?", (t.lower(),)).fetchone()
    if not r and _depth == 0:   # fuzzy fallback, the shortest title that starts with the asked one (also without a plural s)
        c.execute("PRAGMA case_sensitive_like=ON"); q = t.lower().rstrip("s")
        r = c.execute("SELECT title, off FROM p WHERE lt LIKE ? ORDER BY length(title) LIMIT 1", (q.replace("%", "") + "%",)).fetchone()
    if not r: return None
    real, off = r; nxt = c.execute("SELECT nxt FROM b WHERE off=?", (off,)).fetchone()[0]
    for m in re.finditer(r"<page>.*?</page>", _fetch(d, off, nxt), re.S):
        pg = m.group(0); pt = re.search(r"<title>(.*?)</title>", pg)
        if pt and html.unescape(pt.group(1)) == real:
            if "<ns>0</ns>" not in pg: return None
            tx = re.search(r"<text[^>]*>(.*?)</text>", pg, re.S); wt = html.unescape(tx.group(1)) if tx else ""
            red = re.match(r"\s*#REDIRECT\s*\[\[([^\]|#]+)", wt, re.I)
            if red and _depth < 2: return wiki_page(d, red.group(1), _depth + 1)
            return real, wt
    return None
# ---- one lookup as requested by the agent ----
def lookup(q, posted):
    """q: {"source": "urbandictionary", "q"} | {"source": "reddit", "subreddit", "keywords"} | {"source": "wikipedia", "title"} -> text or None"""
    s = q.get("source"); asof = posted + "T00:00:00Z"
    if s == "urbandictionary" and q.get("q"):
        t = slang(q["q"], asof); return f'Urban Dictionary "{q["q"]}": {t}' if t else None
    if s == "wikipedia" and q.get("title"):
        d = dump_for(posted); pg = wiki_page(d, q["title"]) if d else None
        return f"Wikipedia ({d} dump) {pg[0]}: " + re.sub(r"\s+", " ", wikiclean(pg[1]))[:1200] if pg else None
    if s == "reddit" and q.get("subreddit"):
        lines = reddit(q["subreddit"], q.get("keywords", []), posted)
        return f"Reddit r/{q['subreddit']} (14 days before posting):\n" + "\n".join(lines) if lines else None
    return None
if __name__ == "__main__":
    if sys.argv[1] == "build-wiki":
        for d in sys.argv[2].split(","): build_wiki(d)
    elif sys.argv[1] == "wiki": r = wiki_page(sys.argv[2], " ".join(sys.argv[3:])); print(r[0] if r else None, (r[1] if r else "")[:600])
    elif sys.argv[1] == "slang": print(slang(sys.argv[2], sys.argv[3] + "T00:00:00Z"))
