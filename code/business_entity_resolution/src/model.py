"""Logistic regression trained from scratch, using only Python's standard library."""
import math
import random
from .config import SEED
from .features import FEATURE_NAMES


def probability(weights, features):
    z = weights[0] + sum(w * x for w, x in zip(weights[1:], features))
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, z))))


def fit(examples, epochs=20):
    if {label for _, label in examples} != {0, 1}:
        raise ValueError("Training candidates must contain both positive and negative pairs; increase the sample")
    weights = [0.0] * (len(FEATURE_NAMES) + 1)
    order = list(range(len(examples)))
    rng = random.Random(SEED)
    for epoch in range(epochs):
        rng.shuffle(order)
        rate = 0.08 / (1 + epoch * 0.2)
        for i in order:
            features, label = examples[i]
            error = probability(weights, features) - label
            weights[0] -= rate * error
            for j, value in enumerate(features, 1):
                weights[j] -= rate * (error * value + 0.0001 * weights[j])
    return weights


def select(scored, threshold, threshold_extra=None):
    """Matches for one anchor: the most likely candidate if it reaches `threshold`,
    plus any other candidate reaching `threshold_extra` (multi-match businesses)."""
    threshold_extra = threshold if threshold_extra is None else threshold_extra
    if not scored:
        return set()
    top_id, top_p = max(scored, key=lambda item: (item[1], item[0]))
    chosen = {target for target, p in scored if p >= threshold_extra and target != top_id}
    return chosen | {top_id} if top_p >= threshold else set()
