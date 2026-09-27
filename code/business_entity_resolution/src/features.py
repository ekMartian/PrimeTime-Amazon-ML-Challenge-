"""Interpretable pair features; no source IDs or country vocabulary."""
import math
from difflib import SequenceMatcher
from .blocking.blocking import numbers, overlap, retrieval_score
from .blocking.normalize import skeleton

FEATURE_NAMES = ["name_exact", "core_exact", "name_jaccard", "name_sequence",
                 "name_trigrams", "address_exact", "address_jaccard",
                 "address_sequence", "number_jaccard", "number_conflict",
                 "name_missing", "address_missing", "name_address_interaction",
                 "skeleton_jaccard", "number_digit_dropped", "number_closeness",
                 "number_transposed", "number_digit_edits", "extra_words_candidate", "extra_words_anchor",
                 "nospace_match", "skeleton_trigrams", "coarse_jaccard", "acronym_match",
                 "state_match", "state_conflict", "anchor_address_empty", "candidate_address_empty",
                 "candidate_from_s3",
                 "name_min_exact", "name_min_jaccard",
                 "house_match", "house_conflict", "house_closeness", "house_dropped_digit",
                 "house_suffix_conflict", "house_missing", "unit_match", "unit_conflict",
                 "postcode_match", "postcode_conflict", "street_jaccard", "locality_jaccard",
                 "evidence_keys", "evidence_specificity", "found_by_address", "found_by_name",
                 "retrieval_score", "is_best_candidate", "gap_to_best",
                 "name_rarity_overlap", "anchor_unmatched_rarity", "candidate_unmatched_rarity",
                 "anchor_name_rarity"]


# Named groups for ablation runs (train --exclude-features components,names_min).
FEATURE_GROUPS = {
    "components": ["house_match", "house_conflict", "house_closeness", "house_dropped_digit",
                   "house_suffix_conflict", "house_missing", "unit_match", "unit_conflict",
                   "postcode_match", "postcode_conflict", "street_jaccard", "locality_jaccard"],
    "names_min": ["name_min_exact", "name_min_jaccard"],
    "context": ["retrieval_score", "is_best_candidate", "gap_to_best"],
    "evidence": ["evidence_keys", "evidence_specificity", "found_by_address", "found_by_name"],
    "rarity": ["name_rarity_overlap", "anchor_unmatched_rarity", "candidate_unmatched_rarity",
               "anchor_name_rarity"],
}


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


def set_jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def component_features(a, b):
    """Agreement/conflict per parsed address component (house number, unit, postcode, street,
    locality) plus the minimally normalized name, so a shared postcode cannot hide a
    different house number and 31A vs 31B is a conflict."""
    ha, hb = a["house"], b["house"]
    ma, mb = a["house_main"], b["house_main"]
    both = bool(ha and hb)
    closeness = dropped = 0.0
    if ma and mb and len(ma) <= 9 and len(mb) <= 9:
        closeness = 1 / (1 + abs(int(ma) - int(mb)))
        dropped = float(ma != mb and (dropped_digit(ma, mb) or dropped_digit(mb, ma)))
    ua, ub = set(a["units"]), set(b["units"])
    pa, pb = a["postcode"], b["postcode"]
    return [float(bool(a["name_min"]) and a["name_min"] == b["name_min"]),
            overlap(a["name_min"], b["name_min"]),
            float(both and ha == hb), float(both and ha != hb), closeness, dropped,
            float(both and ma == mb and ha != hb), float(not both),
            float(bool(ua & ub)), float(bool(ua and ub) and not ua & ub),
            float(bool(pa and pb) and pa == pb), float(bool(pa and pb) and pa != pb),
            set_jaccard(a["street"], b["street"]), set_jaccard(a["locality"], b["locality"])]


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
    sa, sb = a["state"], b["state"]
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
            float(bool(sa) and sa == sb), float(bool(sa and sb) and sa != sb),
            float(not a["address"]), float(not b["address"]),
            float(b["entity_id"].startswith("S3"))] + component_features(a, b)


def evidence_features(target):
    """How the candidate was found: number of keys, how specific the most specific one was
    (1 = unique, 0 = shared by ~200 records), and whether address or name keys found it."""
    keys_found, smallest, by_address, by_name = target.get("_ev", [0, 201, 0, 0])
    return [min(keys_found, 20) / 20, 1 - math.log1p(smallest) / math.log1p(201),
            float(by_address), float(by_name)]


def _same_word(a, b):
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4:
        sa, sb = skeleton(a), skeleton(b)
        return sa == sb or ratio(a, b) >= 0.8
    return False


def rarity_features(a, b, idf):
    """Name overlap weighted by how rare each word is (idf: word -> 0 common .. 1 unique), and
    the rarest word of each name with no near-spelling in the other. A shared common word
    ("Blue", "Exports") plus a different rare word ("Technology"/"Food", a different surname)
    signals a different business; an extra common word ("Center", "Services") does not."""
    ta, tb = a["core"].split(), b["core"].split()
    if not ta or not tb:
        return [0.0, 0.0, 0.0, max((idf(t) for t in ta), default=0.0)]
    matched_a = [any(_same_word(x, y) for y in tb) for x in ta]
    matched_b = [any(_same_word(y, x) for x in ta) for y in tb]
    wa, wb = [idf(t) for t in ta], [idf(t) for t in tb]
    shared = sum(w for w, m in zip(wa, matched_a) if m) + sum(w for w, m in zip(wb, matched_b) if m)
    total = sum(wa) + sum(wb)
    return [shared / total if total else 0.0,
            max((w for w, m in zip(wa, matched_a) if not m), default=0.0),
            max((w for w, m in zip(wb, matched_b) if not m), default=0.0),
            max(wa)]


def _all_rare(token):
    return 1.0


def candidate_features(row, candidates, idf=None):
    """Pair features plus how this candidate compares with the anchor's other candidates.
    idf: word rarity from the index (CandidateIndex.idf()); every word counts as rare without it.

    Returns [(target_id, features)] in candidate order; used identically in training and prediction."""
    idf = idf or _all_rare
    scores = [retrieval_score(row, target) / 4 for target in candidates]
    best = max(scores, default=0.0)
    return [(target["entity_id"], pair_features(row, target) + evidence_features(target)
             + [score, float(score == best), best - score] + rarity_features(row, target, idf))
            for target, score in zip(candidates, scores)]
