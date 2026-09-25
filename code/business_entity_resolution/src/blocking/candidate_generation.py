"""Disk-backed inverted index. SQLite keeps full source data out of Python RAM."""
import hashlib
import json
import sqlite3
from pathlib import Path

from .blocking import keys, retrieval_score
from .normalize import prepare
from ..config import records, MAX_CANDIDATES, MAX_POSTINGS


def source_signature(paths):
    return [{"path": str(Path(p).resolve()), "bytes": Path(p).stat().st_size,
             "mtime_ns": Path(p).stat().st_mtime_ns} for p in paths]


SCHEMA = "2"


def key_hash(key):
    """64-bit integer for a blocking key: far smaller on disk than the key text.
    A rare collision only adds a candidate, which the ranking step then filters."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big", signed=True)


class CandidateIndex:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA cache_size=-65536")

    @classmethod
    def build(cls, path, paths, keep_ids=None, negative_limit=None):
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
        n = negatives = 0
        try:
            for source in paths:
                for raw in records(source):
                    if negative_limit is not None and raw["entity_id"] not in (keep_ids or set()):
                        if negatives >= negative_limit:
                            continue
                        negatives += 1
                    row = prepare(raw)
                    n += 1
                    obj.db.execute("INSERT INTO records VALUES (?, ?)",
                                   (n, json.dumps(row, ensure_ascii=False)))
                    obj.db.executemany("INSERT INTO postings VALUES (?, ?)",
                                       ((key_hash(key), n) for key in keys(row)))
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

    def close(self):
        self.db.close()
