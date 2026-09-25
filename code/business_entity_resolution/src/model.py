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
