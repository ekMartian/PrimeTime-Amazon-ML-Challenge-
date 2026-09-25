"""Small interpretable pair features; no source IDs or country vocabulary."""
from difflib import SequenceMatcher
from .blocking.blocking import overlap, retrieval_score

FEATURE_NAMES = ["name_exact", "core_exact", "name_jaccard", "name_sequence",
                 "name_trigrams", "address_exact", "address_jaccard",
                 "address_sequence", "number_jaccard", "number_conflict",
                 "name_missing", "address_missing", "name_address_interaction",
                 "skeleton_jaccard", "retrieval_score", "is_best_candidate", "gap_to_best"]


def ratio(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def trigrams(text):
    return {text[i:i + 3] for i in range(max(0, len(text) - 2))}


def pair_features(a, b):
    name = overlap(a["core"], b["core"])
    address = overlap(a["address"], b["address"])
    ta, tb = trigrams(a["core"]), trigrams(b["core"])
    na = " ".join(t for t in a["address"].split() if any(c.isdigit() for c in t))
    nb = " ".join(t for t in b["address"].split() if any(c.isdigit() for c in t))
    return [float(bool(a["name"]) and a["name"] == b["name"]),
            float(bool(a["core"]) and a["core"] == b["core"]), name,
            ratio(a["core"], b["core"]), len(ta & tb) / len(ta | tb) if ta and tb else 0.0,
            float(bool(a["address"]) and a["address"] == b["address"]), address,
            ratio(a["address"], b["address"]), overlap(na, nb),
            float(bool(na and nb) and not set(na.split()) & set(nb.split())),
            float(not a["name"] or not b["name"]),
            float(not a["address"] or not b["address"]), name * address,
            overlap(a["skel"], b["skel"])]


def candidate_features(row, candidates):
    """Pair features plus how this candidate compares with the anchor's other candidates.

    Returns [(target_id, features)] in candidate order; used identically in training and prediction."""
    scores = [retrieval_score(row, target) / 3 for target in candidates]
    best = max(scores, default=0.0)
    return [(target["entity_id"], pair_features(row, target) + [score, float(score == best), best - score])
            for target, score in zip(candidates, scores)]
