"""Bounded, deterministic blocking keys shared by training and inference."""
import json
import re
from itertools import combinations

from .normalize import STATE_NAMES

# Structural address words that say nothing about *which* place it is.
GENERIC_ADDRESS = set("""road street avenue lane drive court place boulevard highway suite unit floor
building apartment plot house door block phase sector nagar colony layout near opposite main cross city
district taluka village post office north south east west market bazar bazaar complex tower estate area
industrial county""".split()) | {w for name in STATE_NAMES for w in name.split()}


JOIN_SKIP = {"and", "of", "for", "the"}


def numbers(address):
    """Digit runs in the address, including those glued to letters (31b, 96b, 50th, 15nd)."""
    return {run.lstrip("0") or "0" for run in re.findall(r"\d+", address)}


def joined_names(core):
    """Name without spaces, whole and first two words: quesada colonial for ~ quesadacolonial.com."""
    words = [t for t in core.split() if t not in JOIN_SKIP]
    out = {"".join(words), "".join(words[:2])}
    return {j for j in out if len(j) >= 6}


def address_words(address):
    words = {t for t in address.split() if len(t) >= 4 and t.isalpha() and t not in GENERIC_ADDRESS}
    return sorted(words, key=lambda t: (-len(t), t))


def keys(row):
    name = row["core"]
    tokens = sorted(set(name.split()), key=lambda t: (-len(t), t))[:6]
    nums = sorted({t for t in row["address"].split() if any(c.isdigit() for c in t)})[:3]
    raw = set()
    if name:
        raw.add(("full", " ".join(sorted(set(name.split())))))   # duplicates removed: "associates associates"
        raw.add(("full_skel", " ".join(sorted(set(row["skel"].split())))))
        raw.add(("full_coarse", " ".join(sorted(set(row["coarse"].split())))))
        for joined in joined_names(name):
            raw.add(("nospace", joined))    # "urology regional group" ~ UROLOGYREGIONALGROUP.COM
        longest = sorted({t for t in name.split() if len(t) >= 2}, key=lambda t: (-len(t), t))[:2]
        if len(longest) == 2:
            raw.add(("pre3",) + tuple(sorted(t[:3] for t in longest)))   # typos late in words: kinmg ~ king
    for token in tokens:
        if len(token) >= 3:
            raw.add(("token", token))
            if len(token) >= 5:
                raw.add(("prefix", token[:4]))
                raw.add(("suffix", token[-4:]))
            for number in nums:
                raw.add(("number_name", number, token[:4]))
    # Pairs of name words stay selective at full scale, where single common words
    # ("traders", "medical") exceed max_postings and are skipped.
    skels = sorted({s for s in row["skel"].split() if len(s) >= 2}, key=lambda t: (-len(t), t))[:4]
    for pair in combinations(sorted(skels), 2):
        raw.add(("pair",) + pair)
    # Name-free address keys: find matches whose name is in another script or entirely
    # different ("Veoriza" at the anchor's exact address).
    longest_numbers = sorted(numbers(row["address"]), key=lambda t: (-len(t), t))[:2]
    state = row["state"]
    for number in longest_numbers:
        for word in address_words(row["address"])[:2]:
            raw.add(("addr", number, word))
        if state and len(number) >= 2:
            raw.add(("num_state", number, state))   # R.S.No.6264 ... Gujarat, whatever the street words
    # Compound keys: a common name word becomes specific again when tied to a place
    # ("sai" alone is too common; "sai" at house 121, in Kolhapur or in Maharashtra is not).
    by_length = sorted({s for s in row["skel"].split() if len(s) >= 2}, key=lambda t: (-len(t), t))
    if row.get("house_main"):
        for s in by_length[:2]:
            raw.add(("skel_house", s, row["house_main"]))
    places = sorted(row.get("locality", []), key=lambda t: (-len(t), t))
    if by_length and places:
        raw.add(("skel_loc", by_length[0], places[0]))
    if name and row.get("state"):
        raw.add(("name_state", " ".join(sorted(set(row["skel"].split()))), row["state"]))
    return sorted(json.dumps((row["country"],) + key, ensure_ascii=False) for key in raw)


ADDRESS_ROUTES = {"addr", "num_state"}


def overlap(a, b):
    left, right = set(a.split()), set(b.split())
    return len(left & right) / len(left | right) if left and right else 0.0


def number_overlap(left, right):
    a, b = numbers(left["address"]), numbers(right["address"])
    return len(a & b) / len(a | b) if a and b else 0.0


def score_parts(left, right):
    """Name agreement (best of words, spelling skeleton, sound code, squashed name) and
    address agreement (words + numbers), each in 0..1 / 0..2."""
    name = max(overlap(left["core"], right["core"]), overlap(left["skel"], right["skel"]),
               overlap(left["coarse"], right["coarse"]),
               float(bool(joined_names(left["core"]) & joined_names(right["core"]))))
    return name, overlap(left["address"], right["address"]) + number_overlap(left, right)


def retrieval_score(left, right):
    """Cheap ranking before the candidate cap: name counts double, then address."""
    name, address = score_parts(left, right)
    return 2 * name + address
