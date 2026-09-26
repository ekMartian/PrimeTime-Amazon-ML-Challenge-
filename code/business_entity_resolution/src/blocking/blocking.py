"""Bounded, deterministic blocking keys shared by training and inference."""
import json
from itertools import combinations

from .normalize import STATE_NAMES

# Structural address words that say nothing about *which* place it is.
GENERIC_ADDRESS = set("""road street avenue lane drive court place boulevard highway suite unit floor
building apartment plot house door block phase sector nagar colony layout near opposite main cross city
district taluka village post office north south east west market bazar bazaar complex tower estate area
industrial county""".split()) | {w for name in STATE_NAMES for w in name.split()}


def numbers(address):
    return {t for t in address.split() if t.isdigit()}


def address_words(address):
    words = {t for t in address.split() if len(t) >= 4 and t.isalpha() and t not in GENERIC_ADDRESS}
    return sorted(words, key=lambda t: (-len(t), t))


def keys(row):
    name = row["core"]
    tokens = sorted(set(name.split()), key=lambda t: (-len(t), t))[:6]
    nums = sorted({t for t in row["address"].split() if any(c.isdigit() for c in t)})[:3]
    raw = set()
    if name:
        raw.add(("full", " ".join(sorted(name.split()))))
        raw.add(("full_skel", " ".join(sorted(row["skel"].split()))))
        joined = name.replace(" ", "")
        if len(joined) >= 6:
            raw.add(("nospace", joined))    # "urology regional group" ~ UROLOGYREGIONALGROUP.COM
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
    for number in longest_numbers:
        for word in address_words(row["address"])[:2]:
            raw.add(("addr", number, word))
    return sorted(json.dumps((row["country"],) + key, ensure_ascii=False) for key in raw)


def overlap(a, b):
    left, right = set(a.split()), set(b.split())
    return len(left & right) / len(left | right) if left and right else 0.0


def number_overlap(left, right):
    a, b = numbers(left["address"]), numbers(right["address"])
    return len(a & b) / len(a | b) if a and b else 0.0


def retrieval_score(left, right):
    name = max(overlap(left["core"], right["core"]), overlap(left["skel"], right["skel"]),
               float(left["core"].replace(" ", "") == right["core"].replace(" ", "") != ""))
    return 2 * name + overlap(left["address"], right["address"]) + number_overlap(left, right)
