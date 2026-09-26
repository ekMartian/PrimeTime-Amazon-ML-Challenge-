"""Disk-backed inverted index. SQLite keeps full source data out of Python RAM."""
import hashlib
import json
import multiprocessing
import sqlite3
from collections import deque
from pathlib import Path

from .blocking import keys, retrieval_score
from .normalize import prepare
from ..config import records, MAX_CANDIDATES, MAX_POSTINGS


def source_signature(paths):
    return [{"path": str(Path(p).resolve()), "bytes": Path(p).stat().st_size,
             "mtime_ns": Path(p).stat().st_mtime_ns} for p in paths]


SCHEMA = "4"


def key_hash(key):
    """64-bit integer for a blocking key: far smaller on disk than the key text.
    A rare collision only adds a candidate, which the ranking step then filters."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big", signed=True)


def _index_batch(rows):
    """Worker side of the index build: the CPU-heavy part (normalize, transliterate, keys)."""
    out = []
    for raw in rows:
        row = prepare(raw)
        out.append((json.dumps(row, ensure_ascii=False), [key_hash(key) for key in keys(row)]))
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
        """)
        n = 0
        try:
            batches = _raw_batches(paths, keep_ids, negative_limit)
            for prepared in _prepared_batches(batches, workers):
                for payload, hashes in prepared:
                    n += 1
                    obj.db.execute("INSERT INTO records VALUES (?, ?)", (n, payload))
                    obj.db.executemany("INSERT INTO postings VALUES (?, ?)", ((h, n) for h in hashes))
                    if n % 25000 == 0:
                        obj.db.commit()
                        print(f"Indexed {n:,} target records", flush=True)
            obj.db.execute("CREATE INDEX postings_key ON postings(key, rid)")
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
        ids = set()
        for key in keys(row):
            hits = self.db.execute("SELECT rid FROM postings WHERE key=? LIMIT ?",
                                   (key_hash(key), max_postings + 1)).fetchall()
            # Ignore overly broad keys rather than arbitrarily taking their first hits.
            if len(hits) <= max_postings:
                ids.update(item[0] for item in hits)
        ids = sorted(ids)
        candidates = []
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            candidates.extend(json.loads(payload) for (payload,) in self.db.execute(
                f"SELECT payload FROM records WHERE rid IN ({','.join('?' * len(chunk))})", chunk))
        candidates.sort(key=lambda item: (-retrieval_score(row, item), item["entity_id"]))
        unique = {}
        for item in candidates:  # a repeated source ID must not appear twice in the output
            unique.setdefault(item["entity_id"], item)
        return list(unique.values())[:max_candidates]

    def key_sizes(self, keys_, max_postings=MAX_POSTINGS):
        """Posting counts (capped at max_postings + 1) for diagnostics."""
        return {key: len(self.db.execute("SELECT rid FROM postings WHERE key=? LIMIT ?",
                                         (key_hash(key), max_postings + 1)).fetchall()) for key in keys_}

    def close(self):
        self.db.close()
