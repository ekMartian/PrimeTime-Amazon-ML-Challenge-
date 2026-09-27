"""Simulate test-time global assignment during validation.

Every S2/S3 record belongs to at most one S1 business. At prediction time all test S1 businesses
are scored, so a record claimed by several of them is kept only for the most probable one. In
validation only a sample of S1 businesses is scored, so this module finds the *other* S1
businesses that would plausibly claim the predicted records: stream the whole S1 file, keep
records sharing a blocking key with a predicted record, score the most similar ones with the
model and thresholds, and return their claims.
"""
import multiprocessing
from collections import deque

from .blocking.blocking import keys, retrieval_score
from .blocking.candidate_generation import CandidateIndex, key_hash
from .blocking.normalize import prepare
from .config import records
from .features import candidate_features
from .model import Scorer, select

_KEYS = frozenset()


def _init(target_keys):
    global _KEYS
    _KEYS = target_keys


def _scan(rows):
    hits = []
    for raw in rows:
        row = prepare(raw)
        hashes = {key_hash(k) for k in keys(row)}
        if hashes & _KEYS:
            hits.append((row, hashes & _KEYS))
    return hits


def _batches(path, exclude, size=2000):
    batch = []
    for raw in records(path):
        if raw["entity_id"] in exclude:
            continue
        batch.append(raw)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _scan_all(path, exclude, target_keys, workers):
    if workers <= 1:
        _init(target_keys)
        for batch in _batches(path, exclude):
            yield from _scan(batch)
        return
    with multiprocessing.get_context("spawn").Pool(workers, initializer=_init, initargs=(target_keys,)) as pool:
        pending = deque()
        for batch in _batches(path, exclude):
            pending.append(pool.apply_async(_scan, (batch,)))
            if len(pending) >= workers * 3:
                yield from pending.popleft().get()
        while pending:
            yield from pending.popleft().get()


def competing_claims(s1_path, index_path, model, targets, exclude, workers, per_target=5, min_score=1.0):
    """targets: {target_id: prepared target row}. Returns [(s1_id, target_id, probability)] for
    outside S1 businesses whose own prediction (same model and thresholds) includes the target."""
    by_hash = {}
    for target, row in targets.items():
        for k in keys(row):
            by_hash.setdefault(key_hash(k), set()).add(target)
    rivals = {}
    for row, hashes in _scan_all(s1_path, exclude, frozenset(by_hash), workers):
        for target in set().union(*(by_hash[h] for h in hashes)):
            score = retrieval_score(row, targets[target])
            if score >= min_score:
                rivals.setdefault(target, []).append((score, row["entity_id"], row))
    chosen = {}
    for target, found in rivals.items():
        for _, rid, row in sorted(found, key=lambda item: (-item[0], item[1]))[:per_target]:
            chosen.setdefault(rid, (row, set()))[1].add(target)
    scorer, index = Scorer(model), CandidateIndex(index_path)
    claims = []
    try:
        for rid, (row, wanted) in sorted(chosen.items()):
            pairs = candidate_features(row, index.candidates(row, model["max_candidates"], model["max_postings"]), index.idf())
            scored = list(zip([t for t, _ in pairs], scorer.score([f for _, f in pairs])))
            picked = select(scored, model["threshold"], model.get("threshold_extra"))
            probs = dict(scored)
            claims.extend((rid, t, probs[t]) for t in picked & wanted)
    finally:
        index.close()
    return claims, len(chosen)


_RIVAL = {}


def _rival_init(model, index_path):
    _RIVAL["scorer"], _RIVAL["index"], _RIVAL["model"] = Scorer(model), CandidateIndex(index_path), model


def _rival_score(jobs):
    scorer, index, model = _RIVAL["scorer"], _RIVAL["index"], _RIVAL["model"]
    out = []
    for rid, row, wanted in jobs:
        pairs = candidate_features(row, index.candidates(row, model["max_candidates"], model["max_postings"]), index.idf())
        probs = dict(zip([t for t, _ in pairs], scorer.score([f for _, f in pairs])))
        out.extend((rid, t, probs[t]) for t in wanted if t in probs)
    return out


def rival_probabilities(s1_path, index_path, model, targets, exclude, workers, per_target=3, min_score=1.0):
    """For each record in `targets` ({id: prepared row}), the highest probability that any S1
    business outside `exclude` gives it (same model, full candidate retrieval). Used to measure
    record-level ownership decisions the way they work on the complete test set.
    Only specific keys (<= max_postings records in the index) are used, as in blocking."""
    by_hash = {}
    index = CandidateIndex(index_path)
    try:
        for target, row in targets.items():
            sizes = index.key_sizes(keys(row), model["max_postings"])
            for k, n in sizes.items():
                if n <= model["max_postings"]:
                    by_hash.setdefault(key_hash(k), set()).add(target)
    finally:
        index.close()
    rivals = {}
    for row, hashes in _scan_all(s1_path, exclude, frozenset(by_hash), workers):
        for target in set().union(*(by_hash[h] for h in hashes)):
            score = retrieval_score(row, targets[target])
            if score >= min_score:
                rivals.setdefault(target, []).append((score, row["entity_id"], row))
    chosen = {}
    for target, found in rivals.items():
        for _, rid, row in sorted(found, key=lambda item: (-item[0], item[1]))[:per_target]:
            chosen.setdefault(rid, [row, set()])[1].add(target)
    jobs = [(rid, row, wanted) for rid, (row, wanted) in sorted(chosen.items())]
    chunks = [jobs[i:i + 200] for i in range(0, len(jobs), 200)]
    best = {}
    if workers > 1 and chunks:
        with multiprocessing.get_context("spawn").Pool(workers, initializer=_rival_init,
                                                        initargs=(model, index_path)) as pool:
            results = pool.imap_unordered(_rival_score, chunks)
            for result in results:
                for _, t, p in result:
                    best[t] = max(best.get(t, 0.0), p)
    else:
        _rival_init(model, index_path)
        for chunk in chunks:
            for _, t, p in _rival_score(chunk):
                best[t] = max(best.get(t, 0.0), p)
        _RIVAL["index"].close()
    return best, len(jobs)
