"""Disk-backed inverted index. SQLite keeps full source data out of Python RAM."""
import functools
import hashlib
import json
import math
import multiprocessing
import sqlite3
from collections import Counter, deque
from pathlib import Path

from .blocking import ADDRESS_ROUTES, keys, retrieval_score, score_parts
from .normalize import prepare
from ..config import records, MAX_CANDIDATES, MAX_POSTINGS


def source_signature(paths):
    return [{"path": str(Path(p).resolve()), "bytes": Path(p).stat().st_size,
             "mtime_ns": Path(p).stat().st_mtime_ns} for p in paths]


SCHEMA = "7"


def key_hash(key):
    """64-bit integer for a blocking key: far smaller on disk than the key text.
    A rare collision only adds a candidate, which the ranking step then filters."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big", signed=True)


def _index_batch(rows):
    """Worker side of the index build: the CPU-heavy part (normalize, transliterate, keys)."""
    out = []
    for raw in rows:
        row = prepare(raw)
        out.append((json.dumps(row, ensure_ascii=False), [key_hash(key) for key in keys(row)],
                    set(row["core"].split())))
    return out


def _raw_batches(paths, keep_ids, negative_limit, size=2000):
    batch, negatives = [], 0
    for source in paths:
        for raw in records(source):
            if negative_limit is not None and raw["entity_id"] not in (keep_ids or set()):
                if negatives >= negative_limit:
                    continue
                negatives += 1
            batch.append(raw)
            if len(batch) >= size:
                yield batch
                batch = []
    if batch:
        yield batch


def _prepared_batches(batches, workers):
    """Yield prepared batches in input order; with workers > 1 at most a few batches are
    in flight at once, so memory stays flat however large the input is."""
    if workers <= 1:
        yield from map(_index_batch, batches)
        return
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.apply_async(_index_batch, (batch,)))
            if len(pending) >= workers * 3:
                yield pending.popleft().get()
        while pending:
            yield pending.popleft().get()


class CandidateIndex:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA cache_size=-65536")
        self._df = None

    def idf(self):
        """Rarity of a name word among the indexed records, 0 (in every record) .. 1 (unique).
        Looked up on demand with a bounded cache, so memory stays flat; words seen once are
        not stored and count as unique."""
        if self._df is None:
            try:
                total = int(dict(self.db.execute("SELECT key, value FROM metadata")).get("records", "1"))
                self.db.execute("SELECT n FROM token_df LIMIT 1").fetchall()
            except sqlite3.OperationalError:   # index from an older version: every word counts as rare
                total = 1
            scale = math.log(total + 1) or 1.0
            db = self.db

            @functools.lru_cache(maxsize=300000)
            def idf(token):
                if total <= 1:
                    return 1.0
                found = db.execute("SELECT n FROM token_df WHERE token=?", (token,)).fetchone()
                return math.log((total + 1) / ((found[0] if found else 1) + 1)) / scale
            self._df = idf
        return self._df

    @classmethod
    def build(cls, path, paths, keep_ids=None, negative_limit=None, workers=1):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite index {path}; choose a fresh path")
        obj = cls(path)
        obj.db.executescript("""
            CREATE TABLE records (rid INTEGER PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE postings (key INTEGER NOT NULL, rid INTEGER NOT NULL);
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE token_df (token TEXT PRIMARY KEY, n INTEGER NOT NULL);
        """)
        n = 0
        df = Counter()
        try:
            batches = _raw_batches(paths, keep_ids, negative_limit)
            for prepared in _prepared_batches(batches, workers):
                for payload, hashes, tokens in prepared:
                    n += 1
                    df.update(tokens)
                    obj.db.execute("INSERT INTO records VALUES (?, ?)", (n, payload))
                    obj.db.executemany("INSERT INTO postings VALUES (?, ?)", ((h, n) for h in hashes))
                    if n % 25000 == 0:
                        obj.db.commit()
                        print(f"Indexed {n:,} target records", flush=True)
            obj.db.execute("CREATE INDEX postings_key ON postings(key, rid)")
            obj.db.executemany("INSERT INTO token_df VALUES (?, ?)", ((t, c) for t, c in df.items() if c >= 2))
            obj.db.execute("INSERT INTO metadata VALUES ('records', ?)", (str(n),))
            obj.db.execute("INSERT INTO metadata VALUES ('complete', '1')")
            obj.db.execute("INSERT INTO metadata VALUES ('schema', ?)", (SCHEMA,))
            obj.db.execute("INSERT INTO metadata VALUES ('sources', ?)",
                           (json.dumps(source_signature(paths)),))
            obj.db.commit()
        except BaseException:
            obj.close()
            raise
        print(f"Index ready: {n:,} targets", flush=True)
        return obj

    def validate_sources(self, paths):
        metadata = dict(self.db.execute("SELECT key,value FROM metadata"))
        if metadata.get("schema") != SCHEMA:
            raise ValueError("Index was built by an older code version; rebuild it without --reuse-index")
        if metadata.get("complete") != "1" or json.loads(metadata["sources"]) != source_signature(paths):
            raise ValueError("Index is incomplete or belongs to another split")

    def candidates(self, row, max_candidates=MAX_CANDIDATES, max_postings=MAX_POSTINGS):
        """Union of hits from keys with <= max_postings postings, ranked, capped at max_candidates.
        Part of the budget is reserved for the best name-only and address-only candidates, so a
        record found through its address (other script, alias name) is not crowded out by
        similar-name distractors. Each candidate carries its retrieval evidence in "_ev":
        [keys that found it, smallest posting count among them, found by address, found by name]."""
        evidence = {}
        for key in keys(row):
            hits = self.db.execute("SELECT rid FROM postings WHERE key=? LIMIT ?",
                                   (key_hash(key), max_postings + 1)).fetchall()
            # Ignore overly broad keys rather than arbitrarily taking their first hits.
            if len(hits) > max_postings:
                continue
            by_address = json.loads(key)[1] in ADDRESS_ROUTES
            for (rid,) in hits:
                ev = evidence.setdefault(rid, [0, max_postings + 1, 0, 0])
                ev[0] += 1
                ev[1] = min(ev[1], len(hits))
                ev[2 if by_address else 3] = 1
        ids = sorted(evidence)
        candidates = []
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            for rid, payload in self.db.execute(
                    f"SELECT rid, payload FROM records WHERE rid IN ({','.join('?' * len(chunk))})", chunk):
                item = json.loads(payload)
                item["_ev"] = evidence[rid]
                candidates.append(item)
        unique = {}
        for item in sorted(candidates, key=lambda c: c["entity_id"]):   # one entry per source ID
            unique.setdefault(item["entity_id"], item)
        pool = list(unique.values())
        parts = {c["entity_id"]: score_parts(row, c) for c in pool}
        combined = lambda c: (-(2 * parts[c["entity_id"]][0] + parts[c["entity_id"]][1]), c["entity_id"])
        reserve = max_candidates // 6
        chosen = {c["entity_id"]: c for c in sorted(pool, key=combined)[:max_candidates - 2 * reserve]}
        for rank in (lambda c: (-parts[c["entity_id"]][0], c["entity_id"]),     # best names
                     lambda c: (-parts[c["entity_id"]][1], c["entity_id"])):    # best addresses
            added = 0
            for c in sorted(pool, key=rank):
                if added >= reserve or len(chosen) >= max_candidates:
                    break
                if c["entity_id"] not in chosen:
                    chosen[c["entity_id"]] = c
                    added += 1
        for c in sorted(pool, key=combined):
            if len(chosen) >= max_candidates:
                break
            chosen.setdefault(c["entity_id"], c)
        return sorted(chosen.values(), key=combined)

    def rows_by_id(self, ids):
        """Prepared records for the given source IDs (one pass over the records table)."""
        out = {}
        for (payload,) in self.db.execute("SELECT payload FROM records"):
            start = payload.find('"entity_id": "') + 14
            entity = payload[start:payload.find('"', start)]
            if entity in ids:
                out[entity] = json.loads(payload)
        return out

    def key_sizes(self, keys_, max_postings=MAX_POSTINGS):
        """Posting counts (capped at max_postings + 1) for diagnostics."""
        return {key: len(self.db.execute("SELECT rid FROM postings WHERE key=? LIMIT ?",
                                         (key_hash(key), max_postings + 1)).fetchall()) for key in keys_}

    def close(self):
        self.db.close()
