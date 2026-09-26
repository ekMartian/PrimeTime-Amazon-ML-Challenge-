"""Interpretable pair features; no source IDs or country vocabulary."""
from difflib import SequenceMatcher
from .blocking.blocking import numbers, overlap, retrieval_score
from .blocking.normalize import STATE_NAMES

FEATURE_NAMES = ["name_exact", "core_exact", "name_jaccard", "name_sequence",
                 "name_trigrams", "address_exact", "address_jaccard",
                 "address_sequence", "number_jaccard", "number_conflict",
                 "name_missing", "address_missing", "name_address_interaction",
                 "skeleton_jaccard", "number_digit_dropped", "number_closeness",
                 "number_transposed", "number_digit_edits", "extra_words_candidate", "extra_words_anchor",
                 "nospace_match", "skeleton_trigrams", "coarse_jaccard", "acronym_match",
                 "state_match", "state_conflict", "anchor_address_empty", "candidate_address_empty",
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


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def dropped_digit(long, short):
    return len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def number_relations(na, nb):
    """How the closest pair of differing address numbers relates. Real data has both true
    matches with small typos (3770 vs 3769, 111 vs 11) and neighbouring businesses
    (31 vs 40, 96 vs 105), so the model gets graded values rather than a yes/no flag:
    dropped digit, closeness 1/(1+gap), swapped digits, and digit edits (0..1)."""
    dropped = closeness = swapped = 0.0
    edits = 1.0
    for a in na:
        for b in nb:
            if a == b or len(a) > 9 or len(b) > 9:
                continue
            if dropped_digit(a, b) or dropped_digit(b, a):
                dropped = 1.0
            closeness = max(closeness, 1 / (1 + abs(int(a) - int(b))))
            if sorted(a) == sorted(b):
                swapped = 1.0
            edits = min(edits, edit_distance(a, b) / 3)
    return dropped, closeness, swapped, min(edits, 1.0)


def states(address):
    return {t for t in address.split() if t in STATE_TOKENS}


def acronym(core):
    words = core.split()
    return "".join(w[0] for w in words) if len(words) >= 2 else ""


def pair_features(a, b):
    name = overlap(a["core"], b["core"])
    address = overlap(a["address"], b["address"])
    ta, tb = trigrams(a["core"]), trigrams(b["core"])
    na, nb = numbers(a["address"]), numbers(b["address"])
    skel_a, skel_b = set(a["skel"].split()), set(b["skel"].split())
    joined_a, joined_b = a["core"].replace(" ", ""), b["core"].replace(" ", "")
    initials_a, initials_b = acronym(a["core"]), acronym(b["core"])
    is_acronym = float(bool(initials_a) and initials_a == joined_b or bool(initials_b) and initials_b == joined_a)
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
            overlap(a["coarse"], b["coarse"]), is_acronym,
            float(bool(sa & sb)), float(bool(sa and sb) and not sa & sb),
            float(not a["address"]), float(not b["address"]),
            float(b["entity_id"].startswith("S3"))]


def candidate_features(row, candidates):
    """Pair features plus how this candidate compares with the anchor's other candidates.

    Returns [(target_id, features)] in candidate order; used identically in training and prediction."""
    scores = [retrieval_score(row, target) / 4 for target in candidates]
    best = max(scores, default=0.0)
    return [(target["entity_id"], pair_features(row, target) + [score, float(score == best), best - score])
            for target, score in zip(candidates, scores)]
