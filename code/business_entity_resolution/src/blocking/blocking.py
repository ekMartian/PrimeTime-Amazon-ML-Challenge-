"""Bounded, deterministic blocking keys shared by training and inference."""
import json
from itertools import combinations


def keys(row):
    name = row["core"]
    tokens = sorted(set(name.split()), key=lambda t: (-len(t), t))[:6]
    numbers = sorted({t for t in row["address"].split() if any(c.isdigit() for c in t)})[:3]
    raw = set()
    if name:
        raw.add(("full", " ".join(sorted(name.split()))))
        raw.add(("full_skel", " ".join(sorted(row["skel"].split()))))
    for token in tokens:
        if len(token) >= 3:
            raw.add(("token", token))
            if len(token) >= 5:
                raw.add(("prefix", token[:4]))
                raw.add(("suffix", token[-4:]))
            for number in numbers:
                raw.add(("number_name", number, token[:4]))
    # Pairs of name words stay selective at full scale, where single common words
    # ("traders", "medical") exceed max_postings and are skipped.
    skels = sorted({s for s in row["skel"].split() if len(s) >= 2}, key=lambda t: (-len(t), t))[:4]
    for pair in combinations(sorted(skels), 2):
        raw.add(("pair",) + pair)
    return sorted(json.dumps((row["country"],) + key, ensure_ascii=False) for key in raw)


def overlap(a, b):
    left, right = set(a.split()), set(b.split())
    return len(left & right) / len(left | right) if left and right else 0.0


def retrieval_score(left, right):
    return (2 * max(overlap(left["core"], right["core"]), overlap(left["skel"], right["skel"]))
            + overlap(left["address"], right["address"]))
