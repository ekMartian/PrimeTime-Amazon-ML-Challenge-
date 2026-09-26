"""Interpretable pair features; no source IDs or country vocabulary."""
from difflib import SequenceMatcher
from .blocking.blocking import numbers, overlap, retrieval_score
from .blocking.normalize import STATE_NAMES

FEATURE_NAMES = ["name_exact", "core_exact", "name_jaccard", "name_sequence",
                 "name_trigrams", "address_exact", "address_jaccard",
                 "address_sequence", "number_jaccard", "number_conflict",
                 "name_missing", "address_missing", "name_address_interaction",
                 "skeleton_jaccard", "number_digit_dropped", "number_near_miss",
                 "number_transposed", "extra_words_candidate", "extra_words_anchor",
                 "nospace_match", "skeleton_trigrams", "state_match", "state_conflict",
                 "candidate_from_s3",
                 "retrieval_score", "is_best_candidate", "gap_to_best"]
STATE_TOKENS = {w for name in STATE_NAMES for w in name.split()}


def ratio(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def trigrams(text):
    return {text[i:i + 3] for i in range(max(0, len(text) - 2))}


def trigram_jaccard(a, b):
    ta, tb = trigrams(a), trigrams(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def dropped_digit(long, short):
    return len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def number_relations(na, nb):
    """How the address numbers relate: a dropped digit (111 vs 11) is typical of a typo in a
    true match; a small gap between equal-length numbers (6428 vs 6419) is typical of a
    neighbouring business; swapped digits (56 vs 65) could be either."""
    dropped = near = swapped = 0.0
    for a in na:
        for b in nb:
            if a == b:
                continue
            if dropped_digit(a, b) or dropped_digit(b, a):
                dropped = 1.0
            if len(a) == len(b) and abs(int(a) - int(b)) <= 20:
                near = 1.0
            if sorted(a) == sorted(b):
                swapped = 1.0
    return dropped, near, swapped


def states(address):
    return {t for t in address.split() if t in STATE_TOKENS}


def pair_features(a, b):
    name = overlap(a["core"], b["core"])
    address = overlap(a["address"], b["address"])
    ta, tb = trigrams(a["core"]), trigrams(b["core"])
    na, nb = numbers(a["address"]), numbers(b["address"])
    skel_a, skel_b = set(a["skel"].split()), set(b["skel"].split())
    joined_a, joined_b = a["core"].replace(" ", ""), b["core"].replace(" ", "")
    if joined_a and joined_a == joined_b:
        nospace = 1.0
    elif min(len(joined_a), len(joined_b)) >= 6 and (joined_a in joined_b or joined_b in joined_a):
        nospace = 0.5
    else:
        nospace = 0.0
    sa, sb = states(a["address"]), states(b["address"])
    return [float(bool(a["name"]) and a["name"] == b["name"]),
            float(bool(a["core"]) and a["core"] == b["core"]), name,
            ratio(a["core"], b["core"]), len(ta & tb) / len(ta | tb) if ta and tb else 0.0,
            float(bool(a["address"]) and a["address"] == b["address"]), address,
            ratio(a["address"], b["address"]), len(na & nb) / len(na | nb) if na and nb else 0.0,
            float(bool(na and nb) and not na & nb),
            float(not a["name"] or not b["name"]),
            float(not a["address"] or not b["address"]), name * address,
            overlap(a["skel"], b["skel"]),
            *number_relations(na, nb),
            min(len(skel_b - skel_a), 3) / 3, min(len(skel_a - skel_b), 3) / 3,
            nospace, trigram_jaccard(a["skel"].replace(" ", ""), b["skel"].replace(" ", "")),
            float(bool(sa & sb)), float(bool(sa and sb) and not sa & sb),
            float(b["entity_id"].startswith("S3"))]


def candidate_features(row, candidates):
    """Pair features plus how this candidate compares with the anchor's other candidates.

    Returns [(target_id, features)] in candidate order; used identically in training and prediction."""
    scores = [retrieval_score(row, target) / 4 for target in candidates]
    best = max(scores, default=0.0)
    return [(target["entity_id"], pair_features(row, target) + [score, float(score == best), best - score])
            for target, score in zip(candidates, scores)]
