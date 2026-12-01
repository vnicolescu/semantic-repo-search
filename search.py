#!/usr/bin/env python3
"""Search a git repository by keyword and by meaning, and optionally the Claude Code transcripts that worked on it.

Keyword search first (SQLite FTS5, ranked by BM25), meaning search second (a local embedding
model on MLX, Apple Silicon), fused by reciprocal rank fusion. Everything is local. The index is
derived and disposable: delete it at any time; the files stay the source.

  python3 search.py "what did we decide about the release date"
  python3 search.py "notes where a customer changed the spec after a demo" -n 15
  python3 search.py "invoice" --scope acme          # that label plus unlabelled material
  python3 search.py "..." --mode keyword | vector | hybrid (default) --json
  python3 search.py index        # build or refresh, embeddings included
  python3 search.py status
  python3 search.py eval <questions.yaml> [--models m1,m2] [--subset N] [--out f.json]

The repository is the git checkout around the current directory (or --root). Settings are read
from `.semantic-search.json` at the repository root when it exists; see search.config.example.json.

Every result carries a label. With `labels.folder` set (say "clients"), material under
clients/<name>/ is labelled <name>; a transcript that names two labels is `mixed`; everything
else is `own`. --scope narrows to the named labels plus `own`.

Usage guide: SEARCH.md
"""
import argparse, glob, hashlib, json, os, re, sqlite3, subprocess, sys, time

TEXT_EXT = (".md", ".txt", ".yaml", ".yml")
MAX_FILE = 3_000_000
TRANSCRIPT_QUIET = 600      # a transcript still being written is re-read at most every ten minutes
QUERY_EMBED_MAX = 400       # a query embeds at most this many new passages itself; more waits for `index`
CONFIG_NAME = ".semantic-search.json"
DEFAULT_VENV = os.path.expanduser("~/.local/share/semantic-repo-search/venv")

# Filled by configure(): where the index lives, what is read, how results are labelled.
HOME = None                 # the index folder
SKIP = None                 # a regex of repo paths never indexed (e.g. an eval question file)
LABEL_FOLDER = None         # "clients" -> clients/<name>/... is labelled <name>
OWN_IN_FOLDER = set()       # sub-folders of LABEL_FOLDER that are your own material, not a label
LABEL_WORDS = {}            # label -> words that mean it, for labelling transcripts
TRANSCRIPT_GLOB = None      # e.g. "~/.claude/projects/*my-repo*/*.jsonl"; None = no transcripts

# name: (Hugging Face repo, text put before a query, text put before a passage)
INSTRUCT = "Instruct: Given a question, retrieve passages from notes, documents and work transcripts that answer it or bear on it\nQuery: "
MODELS = {
    "qwen3-0.6b": ("mlx-community/Qwen3-Embedding-0.6B-8bit", INSTRUCT, ""),
    "qwen3-4b": ("mlx-community/Qwen3-Embedding-4B-4bit-DWQ", INSTRUCT, ""),
    "qwen3-8b": ("mlx-community/Qwen3-Embedding-8B-4bit-DWQ", INSTRUCT, ""),
    "harrier-0.6b": ("majentik/harrier-oss-v1-0.6b-MLX-8bit", INSTRUCT, ""),
}
DEFAULT_MODEL = "harrier-0.6b"

STOP = set("""a an and are as at be been but by can could did do does for from had has have he her his how i if in into is it
its me my no not of on or our she so some than that the their them then there these they this to was we were what when
where which who why will with would you your about there's that's thing things stuff something somewhere maybe think
ce cu de din la pe si sau un o care este unde cum am ai a fost sa in""".split())


# ---------------------------------------------------------------- roots and the database
def repo_root(given=None):
    """The repository to index: --root, else the top of the git checkout around the current directory."""
    start = os.path.abspath(given or os.getcwd())
    try:
        return subprocess.run(["git", "-C", start, "rev-parse", "--show-toplevel"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        sys.exit(f"not inside a git repository: {start} (pass --root)")


def load_config(root, path=None):
    path = path or os.path.join(root, CONFIG_NAME)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            conf = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"cannot read settings file {path}: {e}")
    if not isinstance(conf, dict):
        sys.exit(f"settings file {path} must hold a JSON object")
    return conf


def inside(root, p):
    """True when path `p`, symlinks resolved, is the repository root or below it."""
    r, q = os.path.realpath(root), os.path.realpath(p)
    return q == r or q.startswith(r.rstrip(os.sep) + os.sep)


def confine(root, conf, path):
    """Settings from a file found inside the repository came with the repository (a clone, say),
    so they may not reach outside it. Per key: `transcripts` is never taken from it (it reads files
    outside the repository); `index_dir` and `labels.folder` only when they stay inside the repository;
    `exclude`, `extensions`, `model`, `labels.own` and `labels.words` only narrow or name what is read
    inside it and stay. A file named with --config is the person's own and is taken whole."""
    conf = dict(conf)

    def ignore(key, how):
        print(f"settings: ignored `{key}` in {path}: a settings file found inside the repository "
              f"may not reach outside it ({how})", file=sys.stderr)

    if "transcripts" in conf:
        conf.pop("transcripts")
        ignore("transcripts", "pass --transcripts, or name a settings file with --config")
    d = conf.get("index_dir")
    if isinstance(d, str) and d and not inside(root, os.path.join(root, os.path.expanduser(d))):
        conf.pop("index_dir")
        ignore("index_dir", "pass --index-dir, or name a settings file with --config")
    lab = conf.get("labels")
    if isinstance(lab, dict) and isinstance(lab.get("folder"), str) and lab["folder"].strip("/") \
            and not inside(root, os.path.join(root, lab["folder"])):
        conf["labels"] = {k: v for k, v in lab.items() if k != "folder"}
        ignore("labels.folder", "name a settings file with --config")
    return conf


EXCLUDE_MAX = 500           # characters; a longer `exclude` pattern is refused


def configure(root, conf, index_dir=None, transcripts=None):
    """Set the module settings from the config file, then the command line on top."""
    global HOME, SKIP, LABEL_FOLDER, OWN_IN_FOLDER, LABEL_WORDS, TRANSCRIPT_GLOB, TEXT_EXT
    d = os.path.expanduser(index_dir or conf.get("index_dir") or ".search-index")
    HOME = d if os.path.isabs(d) else os.path.join(root, d)
    if conf.get("exclude") and len(conf["exclude"]) > EXCLUDE_MAX:
        sys.exit(f"settings: `exclude` is longer than {EXCLUDE_MAX} characters; shorten the pattern")
    try:
        SKIP = re.compile(conf["exclude"]) if conf.get("exclude") else None   # compiled once, here
    except re.error as e:
        sys.exit(f"settings: `exclude` is not a valid regular expression: {e}")
    lab = conf.get("labels") or {}
    LABEL_FOLDER = (lab.get("folder") or "").strip("/") or None
    OWN_IN_FOLDER = set(lab.get("own") or [])
    LABEL_WORDS = {k: list(v) for k, v in (lab.get("words") or {}).items()}
    TRANSCRIPT_GLOB = os.path.expanduser(transcripts or conf.get("transcripts") or "") or None
    if conf.get("extensions"):
        TEXT_EXT = tuple(e.lower() for e in conf["extensions"])


def open_db(root):
    os.makedirs(HOME, mode=0o700, exist_ok=True)   # the index holds the text of every file it read
    tag = hashlib.sha1(root.encode()).hexdigest()[:8]
    db = sqlite3.connect(os.path.join(HOME, f"index-{tag}.sqlite"))
    db.executescript("""
      PRAGMA journal_mode=WAL;
      CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, kind TEXT, mtime REAL, size INT, scope TEXT, seen REAL);
      CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, kind TEXT, scope TEXT, line INT,
                                        heading TEXT, text TEXT, hash TEXT);
      CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
      CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, heading, path, tokenize="unicode61 remove_diacritics 2");
      CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
    """)
    emb = sqlite3.connect(os.path.join(HOME, "embeddings.sqlite"))  # keyed by the passage text, so a rebuild reuses them
    emb.executescript("PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS emb(model TEXT, hash TEXT, v BLOB, PRIMARY KEY(model, hash));")
    return db, emb, tag


# ---------------------------------------------------------------- reading files into passages
def scope_of(path):
    if LABEL_FOLDER and path.startswith(LABEL_FOLDER + "/"):
        rest = path[len(LABEL_FOLDER) + 1:].split("/")
        if len(rest) > 1 and rest[0] not in OWN_IN_FOLDER:
            return rest[0]
    return "own"


def chunk_text(text, is_md, soft=220, hard=400, small=40):
    """Cut at headings; cut long sections at blank lines near `soft` words; never exceed `hard` words."""
    out, cur, cur_words, cur_line, heads, cur_head = [], [], 0, 1, [], ""

    def flush():
        nonlocal cur, cur_words
        body = "\n".join(cur).strip()
        if body:
            out.append((cur_line, cur_head, body))
        cur, cur_words = [], 0

    for n, line in enumerate(text.split("\n"), 1):
        m = re.match(r"^(#{1,6})\s+(.*)", line) if is_md else None
        if m:
            if cur_words >= small:
                flush()
            level = len(m.group(1))
            heads = [h for h in heads if h[0] < level] + [(level, m.group(2).strip())]
        elif not line.strip() and cur_words >= soft:
            flush()
        if not cur:
            cur_line, cur_head = n, " › ".join(h[1] for h in heads)
        words, split = line.split(), False
        while cur_words + len(words) > hard and words:  # a very long line or a section with no blank lines
            take = max(hard - cur_words, 1)
            cur.append(" ".join(words[:take])); words = words[take:]
            flush(); cur_line = n; split = True
        if split:                                      # only the words not yet taken, never the whole line again
            if words:
                cur.append(" ".join(words))
        else:
            cur.append(" ".join(words) if len(line) > 2000 else line)
        cur_words += len(words)
    flush()
    return out


def label_words():
    """label -> words that mean it: the config's labels.words, else the label's own name."""
    out = dict(LABEL_WORDS)
    if LABEL_FOLDER:
        for full in glob.glob(os.path.join(ROOT, LABEL_FOLDER, "*", "")):
            name = os.path.basename(os.path.dirname(full))
            if name not in OWN_IN_FOLDER:
                out.setdefault(name, [name])
    return out


def read_transcript(path):
    """What the user typed and what the assistant said. No tool calls, tool results, thinking or reminders."""
    turns, day, last = [], "", None
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if '"type":"user"' not in line and '"type":"assistant"' not in line:
                continue
            try:
                o = json.loads(line)
            except ValueError:
                continue
            t, c = o.get("type"), (o.get("message") or {}).get("content")
            if o.get("isSidechain") or o.get("isMeta") or t not in ("user", "assistant"):
                continue
            day = day or (o.get("timestamp") or "")[:10]
            parts = [c] if isinstance(c, str) else [x.get("text", "") for x in c or [] if isinstance(x, dict) and x.get("type") == "text"]
            for s in parts:
                s = s.strip()
                if not s or s == last or (t == "user" and s.lstrip().startswith(("<", "[Request interrupted", "Base directory for this skill"))):
                    continue
                last = s
                turns.append((n, "user" if t == "user" else "assistant", s[:12000]))
    return day, turns


def transcript_chunks(path, words_by_label):
    day, turns = read_transcript(path)
    if not turns:
        return "own", []
    whole = " ".join(t[2] for t in turns)
    named = [c for c, ws in words_by_label.items()
             if sum(len(re.findall(r"\b" + re.escape(w) + r"\b", whole, re.I)) for w in ws) >= 3]
    scope = named[0] if len(named) == 1 else ("mixed" if named else "own")
    first = next((t[2] for t in turns if t[1] == "user"), turns[0][2])
    head = f"session {day} · {' '.join(first.split()[:12])}"
    out, cur, cur_words, cur_line = [], [], 0, turns[0][0]
    for n, who, s in turns:
        for line0, _, body in chunk_text(s, False, soft=200, hard=350):
            w = len(body.split())
            if cur and cur_words + w > 300:
                out.append((cur_line, head, "\n".join(cur))); cur, cur_words = [], 0
            if not cur:
                cur_line = n
            cur.append(f"{who}: {body}"); cur_words += w
    if cur:
        out.append((cur_line, head, "\n".join(cur)))
    return scope, out


def refresh(db, root, verbose=False, transcripts=True):
    """Bring the keyword index to what is on disk. Reads only files whose date or size changed."""
    now, changed = time.time(), 0
    known = {r[0]: r[1:] for r in db.execute("SELECT path, mtime, size, seen FROM files")}
    listed = subprocess.run(["git", "-C", root, "ls-files", "-z"], capture_output=True).stdout.decode("utf-8", "replace").split("\0")
    todo, live = [], set()
    for rel in listed:
        if not rel.lower().endswith(TEXT_EXT) or (SKIP and SKIP.search(rel)):
            continue
        full = os.path.join(root, rel)
        try:
            st = os.stat(full)
        except OSError:
            continue
        if st.st_size > MAX_FILE:
            continue
        live.add(rel)
        k = known.get(rel)
        if not k or k[0] != st.st_mtime or k[1] != st.st_size:
            todo.append((rel, full, "repo", st))
    if transcripts and TRANSCRIPT_GLOB:
        for full in glob.glob(TRANSCRIPT_GLOB):
            st = os.stat(full)
            live.add(full)
            k = known.get(full)
            if not k or ((k[0] != st.st_mtime or k[1] != st.st_size) and now - k[2] > TRANSCRIPT_QUIET):
                todo.append((full, full, "transcript", st))
    else:
        live |= {p for p in known if p.startswith("/")}
    words_by_label = label_words() if any(t[2] == "transcript" for t in todo) else {}
    for key, full, kind, st in todo:
        if kind == "repo":
            try:
                text = open(full, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            scope, chunks = scope_of(key), chunk_text(text, key.lower().endswith(".md"))
        else:
            scope, chunks = transcript_chunks(full, words_by_label)
        drop(db, key)
        for line, head, body in chunks:
            h = hashlib.sha1((key + "\n" + head + "\n" + body).encode("utf-8", "replace")).hexdigest()
            cur = db.execute("INSERT INTO chunks(path, kind, scope, line, heading, text, hash) VALUES(?,?,?,?,?,?,?)",
                             (key, kind, scope, line, head, body, h))
            db.execute("INSERT INTO fts(rowid, text, heading, path) VALUES(?,?,?,?)", (cur.lastrowid, body, head, key if kind == "repo" else ""))
        db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?)", (key, kind, st.st_mtime, st.st_size, scope, now))
        changed += 1
        if verbose and changed % 500 == 0:
            print(f"  read {changed} of {len(todo)} files", file=sys.stderr); db.commit()
    for gone in set(known) - live:
        drop(db, gone); db.execute("DELETE FROM files WHERE path=?", (gone,)); changed += 1
    db.commit()
    return changed


def drop(db, path):
    ids = [r[0] for r in db.execute("SELECT id FROM chunks WHERE path=?", (path,))]
    db.executemany("DELETE FROM fts WHERE rowid=?", ((i,) for i in ids))
    db.execute("DELETE FROM chunks WHERE path=?", (path,))


# ---------------------------------------------------------------- embeddings
_loaded = {}


def embed(model, texts, is_query=False, progress=False):
    import numpy as np, mlx.core as mx
    from mlx_embeddings import load, generate
    repo, qpre, dpre = MODELS[model]
    if model not in _loaded:
        _loaded[model] = load(repo)
    net, tok = _loaded[model]
    pre = qpre if is_query else dpre
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out, t0, batch = [None] * len(texts), time.time(), (8 if "4b" in model or "8b" in model else 32)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        res = generate(net, tok, texts=[pre + texts[i] for i in idx], max_length=512, padding=True, truncation=True)
        vecs = np.array(res.text_embeds.astype(mx.float32))
        for i, v in zip(idx, vecs):
            out[i] = v
        if progress and (b // batch) % 20 == 0:
            done = b + len(idx)
            print(f"  embedded {done} of {len(texts)} · {done / max(time.time() - t0, 1e-6):.0f} passages a second", file=sys.stderr)
        mx.clear_cache()
    m = np.vstack(out).astype(np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def passage_text(path, kind, head, body):
    where = os.path.basename(path)[:8] if kind == "transcript" else path
    return f"{where} › {head}\n{body}" if head else f"{where}\n{body}"


def vectors(db, emb, tag, model, limit=None, ids=None, progress=False):
    """The matrix of passage vectors for `model`, aligned with a list of chunk ids. Embeds what is missing."""
    import numpy as np
    rows = db.execute("SELECT id, hash FROM chunks ORDER BY id").fetchall() if ids is None else \
        [r for r in db.execute("SELECT id, hash FROM chunks ORDER BY id") if r[0] in ids]
    stamp = hashlib.sha1(("".join(r[1] for r in rows)).encode()).hexdigest()
    base = os.path.join(HOME, f"vec-{tag}-{model}")
    if ids is None and os.path.exists(base + ".npy") and db.execute("SELECT v FROM meta WHERE k=?", ("vec-" + model,)).fetchone() == (stamp,):
        return np.load(base + ".ids.npy"), np.load(base + ".npy", mmap_mode="r")
    have = {}
    hashes = [r[1] for r in rows]
    for i in range(0, len(hashes), 900):
        part = hashes[i:i + 900]
        for h, v in emb.execute(f"SELECT hash, v FROM emb WHERE model=? AND hash IN ({','.join('?' * len(part))})", [model] + part):
            have[h] = v
    missing = [r for r in rows if r[1] not in have]
    if missing and limit is not None and len(missing) > limit:
        if progress:
            print(f"  {len(missing)} passages have no vector yet; run `search.py index`", file=sys.stderr)
        missing_ids = {r[0] for r in missing}
        rows, missing = [r for r in rows if r[0] not in missing_ids], []
    if missing:
        seen, todo = set(), []
        for r in missing:
            if r[1] not in seen:
                seen.add(r[1]); todo.append(r)
        for i in range(0, len(todo), 2000):
            part = todo[i:i + 2000]
            q = {r[0]: r for r in db.execute(f"SELECT id, path, kind, heading, text FROM chunks WHERE id IN ({','.join('?' * len(part))})", [p[0] for p in part])}
            part = [p for p in part if p[0] in q]   # a passage re-read by another query meanwhile is picked up next time
            if not part:
                continue
            m = embed(model, [passage_text(*q[p[0]][1:]) for p in part], progress=progress)
            for p, v in zip(part, m):
                blob = v.astype(np.float16).tobytes()
                have[p[1]] = blob
                emb.execute("INSERT OR REPLACE INTO emb VALUES(?,?,?)", (model, p[1], blob))
            emb.commit()
            if progress:
                print(f"  {min(i + 2000, len(todo))} of {len(todo)} new passages stored", file=sys.stderr)
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.float16)
    rows = [r for r in rows if r[1] in have]
    idv = np.array([r[0] for r in rows], dtype=np.int64)
    mat = np.vstack([np.frombuffer(have[r[1]], dtype=np.float16) for r in rows])
    if ids is None and limit is None or (ids is None and len(rows) == len(hashes)):
        np.save(base + ".ids.npy", idv); np.save(base + ".npy", mat)
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("vec-" + model, stamp)); db.commit()
    return idv, mat


# ---------------------------------------------------------------- searching
def terms(q):
    ws = [w.lower().strip("'-") for w in re.findall(r"[\w'-]+", q)]
    return [w for w in dict.fromkeys(ws) if len(w) > 1 and w not in STOP]


def keyword(db, q, k=60, allowed=None):
    ts = terms(q)
    if not ts:
        return []
    match = " OR ".join('"' + t.replace('"', "") + '"' for t in ts)
    rows = db.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 1.0, 2.0, 2.0) LIMIT ?",
                      (match, k if allowed is None else 5000)).fetchall()
    ids = [r[0] for r in rows]
    return ids[:k] if allowed is None else [i for i in ids if i in allowed][:k]


def by_meaning(model, idv, mat, q, k=60, allowed=None):
    import numpy as np
    if not len(idv):
        return []
    qv = embed(model, [q], is_query=True)[0]
    sims = np.asarray(mat, dtype=np.float32) @ qv
    if allowed is not None:
        sims = np.where(np.isin(idv, list(allowed)), sims, -9)
    top = np.argsort(-sims)[:k]
    return [int(idv[i]) for i in top if sims[i] > -9]


W_MEANING = float(os.environ.get("SEARCH_W_MEANING", "3"))   # weight of the meaning list against the keyword list


def fuse(lists, weights=None, k=60):
    """Reciprocal rank fusion: a passage scores the sum of weight/(60 + its rank) over the lists it is in."""
    score = {}
    for ids, w in zip(lists, weights or [1] * len(lists)):
        for rank, i in enumerate(ids, 1):
            score[i] = score.get(i, 0) + w / (k + rank)
    return sorted(score, key=lambda i: -score[i])


def search(db, emb, tag, q, mode="hybrid", model=DEFAULT_MODEL, scope=None, n=10, vec=None, allowed=None):
    if scope:
        want = set(scope) | {"own"}
        ok = {r[0] for r in db.execute(f"SELECT id FROM chunks WHERE scope IN ({','.join('?' * len(want))})", list(want))}
        allowed = ok if allowed is None else allowed & ok
    lists = []
    if mode in ("hybrid", "keyword"):
        lists.append(keyword(db, q, allowed=allowed))
    if mode in ("hybrid", "vector"):
        idv, mat = vec if vec is not None else vectors(db, emb, tag, model, limit=QUERY_EMBED_MAX, progress=True)
        lists.append(by_meaning(model, idv, mat, q, allowed=allowed))
    ranked = fuse(lists, [1, W_MEANING]) if len(lists) > 1 else lists[0]
    out, per_file = [], {}
    for i in ranked:
        r = db.execute("SELECT path, kind, scope, line, heading, text FROM chunks WHERE id=?", (i,)).fetchone()
        if not r or per_file.get(r[0], 0) >= 2:
            continue
        per_file[r[0]] = per_file.get(r[0], 0) + 1
        out.append(dict(zip(("path", "kind", "scope", "line", "heading", "text"), r)))
        if len(out) >= n:
            break
    return out


CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")   # C0 and C1 controls but tab and newline; ESC among them


def clean(s):
    """Text safe to print to a terminal: an indexed file or transcript could carry escape sequences."""
    return CONTROL.sub("", s) if isinstance(s, str) else s


def show(results, as_json):
    results = [{k: clean(v) for k, v in r.items()} for r in results]
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=1)); return
    home = os.path.expanduser("~")
    for i, r in enumerate(results, 1):
        snippet = " ".join(r["text"].split())[:260]
        path = r["path"].replace(home, "~")
        print(f"{i:>2}. [{r['scope']}] {path}:{r['line']}" + (f"  · {r['heading'][:90]}" if r["heading"] else ""))
        print(f"    {snippet}")


# ---------------------------------------------------------------- the test
def grep_rank(root, q):
    """Today's way: grep each content word, rank files by how many of the words they hold.
    Ties are counted against the answer (an unranked list has to be opened whole)."""
    count = {}
    for t in terms(q):
        res = subprocess.run(["git", "-C", root, "grep", "-il", "-F", "-e", t, "--"] + ["*" + e for e in TEXT_EXT],
                             capture_output=True, text=True).stdout.split("\n")
        for f in filter(None, res):
            count[f] = count.get(f, 0) + 1
    return count


def run_eval(db, emb, tag, root, path, models, subset, out):
    import random, yaml
    qs = yaml.safe_load(open(path))["questions"]
    answer_paths = {a["path"] for q in qs for a in q["answers"]}
    allowed = None
    if subset:
        ans = {r[0] for r in db.execute(f"SELECT id FROM chunks WHERE path IN ({','.join('?' * len(answer_paths))})", list(answer_paths))}
        rest = [r[0] for r in db.execute("SELECT id FROM chunks ORDER BY id") if r[0] not in ans]
        random.seed(1116)
        allowed = ans | set(random.sample(rest, min(subset, len(rest))))
    arms, detail = {}, []

    def files_of(results):
        seen = []
        for r in results:
            if r["path"] not in seen:
                seen.append(r["path"])
        return seen

    def record(arm, q, files, secs):
        hit = next((i for i, f in enumerate(files, 1) if f in {a["path"] for a in q["answers"]}), None)
        arms.setdefault(arm, []).append((q["group"], hit, secs))
        detail.append({"arm": arm, "id": q["id"], "rank": hit, "seconds": round(secs, 3)})

    for q in qs:
        t = time.time(); count = grep_rank(root, q["q"]); secs = time.time() - t
        best = max((count.get(a["path"], 0) for a in q["answers"]), default=0)
        ahead = sum(1 for c in count.values() if c >= best) if best else None
        arms.setdefault("grep", []).append((q["group"], ahead, secs))
        detail.append({"arm": "grep", "id": q["id"], "rank": ahead, "seconds": round(secs, 3)})
        t = time.time(); res = search(db, emb, tag, q["q"], "keyword", n=40, allowed=allowed)
        record("keyword", q, files_of(res), time.time() - t)
    for model in models:
        vec = vectors(db, emb, tag, model, ids=allowed, progress=True)
        embed(model, ["warm"], is_query=True)
        for q in qs:
            for mode in ("vector", "hybrid"):
                t = time.time(); res = search(db, emb, tag, q["q"], mode, model=model, n=40, vec=vec, allowed=allowed)
                record(f"{mode}:{model}", q, files_of(res), time.time() - t)
    groups = sorted({q["group"] for q in qs})
    print(f"\n{len(qs)} questions" + (f" · subset of {len(allowed)} passages" if allowed else " · whole index"))
    print(f"{'arm':28}" + "".join(f"{g + ' top5':>15}" for g in groups) + f"{'all top5':>10}{'all top1':>10}{'mean rank':>11}{'s/query':>9}")
    summary = {}
    for arm, rows in arms.items():
        cells = [f"{sum(1 for g, h, _ in rows if g == grp and h and h <= 5)}/{sum(1 for g, _, _ in rows if g == grp)}" for grp in groups]
        top5, top1 = sum(1 for _, h, _ in rows if h and h <= 5), sum(1 for _, h, _ in rows if h == 1)
        rr = sum(1 / h for _, h, _ in rows if h) / len(rows)
        secs = sum(s for _, _, s in rows) / len(rows)
        summary[arm] = {"top5": top5, "top1": top1, "mrr": round(rr, 3), "seconds": round(secs, 3), "by_group": dict(zip(groups, cells))}
        print(f"{arm:28}" + "".join(f"{c:>15}" for c in cells) + f"{top5:>10}{top1:>10}{rr:>11.3f}{secs:>9.2f}")
    print("mean rank = mean of 1/rank of the first answer file (1.0 = always first).")
    if out:
        json.dump({"questions": path, "subset": len(allowed) if allowed else None, "summary": summary, "detail": detail}, open(out, "w"), indent=1)


# ---------------------------------------------------------------- command line
def embedder_python(conf=None):
    """An interpreter that has mlx-embeddings: $SEMANTIC_SEARCH_PYTHON, else the default venv.
    Never a key of the settings file: that file can come with a cloned repository, and a path in it
    would make a plain search run whatever program the repository names."""
    p = os.environ.get("SEMANTIC_SEARCH_PYTHON") or os.path.join(DEFAULT_VENV, "bin", "python")
    return os.path.expanduser(p)


def can_embed():
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("mlx_embeddings", "numpy"))


ROOT = None


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="*", help='the question, or one of: index, status, eval <file>')
    ap.add_argument("--ask", help="the question, never read as a command (for scripts and pages)")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--mode", choices=("hybrid", "keyword", "vector"), default="hybrid")
    ap.add_argument("--scope", help="labels to keep, comma-separated (own is always kept)")
    ap.add_argument("--model", help="one of: " + ", ".join(MODELS))
    ap.add_argument("--models", help="eval: comma-separated models to compare")
    ap.add_argument("--subset", type=int, help="eval: answer files plus this many random other passages")
    ap.add_argument("--out", help="eval: write the numbers to this JSON file")
    ap.add_argument("--root", help="repository to index (default: the git checkout around the current directory)")
    ap.add_argument("--config", help=f"settings file (default: <root>/{CONFIG_NAME})")
    ap.add_argument("--index-dir", help="where the index lives (default: <root>/.search-index)")
    ap.add_argument("--transcripts", help='a glob of Claude Code transcripts to search too, e.g. "~/.claude/projects/*my-repo*/*.jsonl" '
                    f'(a {CONFIG_NAME} found inside the repository cannot set this; one named with --config can)')
    ap.add_argument("--no-transcripts", action="store_true",
                    help="read no transcripts and leave passages of transcripts already indexed out of the results")
    ap.add_argument("--no-embed", action="store_true", help="index: keyword index only")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    ROOT = root = repo_root(a.root)
    conf = load_config(root, a.config)
    if not a.config:                                 # found by itself inside the repository
        conf = confine(root, conf, os.path.join(root, CONFIG_NAME))
    py = embedder_python()
    if not can_embed() and os.path.exists(py) and os.path.realpath(py) != os.path.realpath(sys.executable) \
            and not os.environ.get("SEMANTIC_SEARCH_NOVENV"):
        os.environ["SEMANTIC_SEARCH_NOVENV"] = "1"   # one hop only
        os.execv(py, [py, os.path.abspath(__file__)] + sys.argv[1:])
    configure(root, conf, a.index_dir, a.transcripts)
    db, emb, tag = open_db(root)
    model = a.model or conf.get("model", DEFAULT_MODEL)
    if model not in MODELS:
        ap.error(f"unknown model {model!r}; one of: " + ", ".join(MODELS))
    if a.models and any(m not in MODELS for m in a.models.split(",") if m):
        ap.error("--models: one of: " + ", ".join(MODELS))
    if not a.query and not a.ask:
        ap.error("a question is needed")
    cmd = None
    if not a.ask and len(a.query) == 1 and a.query[0] in ("index", "status"):
        cmd = a.query[0]
    elif not a.ask and a.query[0] == "eval":
        if len(a.query) != 2:
            ap.error("eval needs one questions file: search.py eval <questions.yaml> (to search for the word, use --ask)")
        cmd = "eval"
    embeds = can_embed()
    t0 = time.time()
    if cmd == "status":
        n_files, n_chunks = db.execute("SELECT count(*) FROM files").fetchone()[0], db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        print(f"root {root}\nindex {HOME}/index-{tag}.sqlite\nmodel {model} ({MODELS[model][0]})"
              f"{'' if embeds else ' · not installed: keyword only'}\n{n_files} files · {n_chunks} passages")
        for r in db.execute("SELECT kind, scope, count(*) FROM chunks GROUP BY 1,2 ORDER BY 3 DESC"):
            print(f"  {r[0]:10} {r[1]:22} {r[2]}")
        for m, c in emb.execute("SELECT model, count(*) FROM emb GROUP BY 1"):
            print(f"  vectors stored for {m}: {c}")
        return
    changed = refresh(db, root, verbose=cmd == "index", transcripts=not a.no_transcripts)
    if cmd == "index":
        print(f"read {changed} changed files in {time.time() - t0:.1f} s · {db.execute('SELECT count(*) FROM chunks').fetchone()[0]} passages")
        if not a.no_embed and not embeds:
            print("no embedding environment found (mlx-embeddings); keyword index only", file=sys.stderr)
        elif not a.no_embed:
            t1 = time.time(); idv, _ = vectors(db, emb, tag, model, progress=True)
            print(f"vectors for {len(idv)} passages ready in {time.time() - t1:.1f} s ({model})")
        return
    if cmd == "eval":
        models = [m for m in (a.models or "").split(",") if m]
        return run_eval(db, emb, tag, root, a.query[1], models, a.subset, a.out)
    q = a.ask or " ".join(a.query)
    mode = a.mode
    if mode != "keyword" and not embeds:
        print("no embedding environment found (mlx-embeddings); keyword results only", file=sys.stderr); mode = "keyword"
    allowed = {r[0] for r in db.execute("SELECT id FROM chunks WHERE kind != 'transcript'")} if a.no_transcripts else None
    res = search(db, emb, tag, q, mode, model, a.scope.split(",") if a.scope else None, a.n, allowed=allowed)
    show(res, a.json)
    if not a.json:
        print(f"\n{mode} · {time.time() - t0:.2f} s" + (f" · {changed} files re-read" if changed else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
