"""Pair classifiers: gradient-boosted trees (LightGBM, MIT) or logistic regression (stdlib only)."""
import math
import random
from .config import SEED
from .features import FEATURE_NAMES

# Conservative fixed settings: no tuning on the validation anchors, so the reported
# validation score is not optimised twice.
LGBM_PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
               "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
               "seed": SEED, "deterministic": True, "num_threads": 4, "verbose": -1}
LGBM_ROUNDS = 400


def lightgbm_available():
    try:
        import lightgbm  # noqa: F401
        return True
    except (ImportError, OSError):   # OSError: missing libomp on some Macs
        return False


def probability(weights, features):
    z = weights[0] + sum(w * x for w, x in zip(weights[1:], features))
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, z))))


def fit(examples, epochs=20):
    """Logistic regression by stochastic gradient descent with L2 regularisation."""
    check_labels(examples)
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


def fit_lgbm(examples, threads=4):
    """Gradient-boosted trees; returns the model as text so it can live inside model.json."""
    import lightgbm
    import numpy
    check_labels(examples)
    x = numpy.asarray([features for features, _ in examples], dtype=numpy.float32)
    y = numpy.asarray([label for _, label in examples], dtype=numpy.float32)
    booster = lightgbm.train({**LGBM_PARAMS, "num_threads": max(1, threads)},
                             lightgbm.Dataset(x, y, feature_name=FEATURE_NAMES), num_boost_round=LGBM_ROUNDS)
    return booster.model_to_string()


def mask(row, excluded):
    row = list(row)
    for i in excluded:
        row[i] = 0.0
    return row


def check_labels(examples):
    if {label for _, label in examples} != {0, 1}:
        raise ValueError("Training candidates must contain both positive and negative pairs; increase the sample")


class Scorer:
    """Scores batches of feature vectors with whichever model a model.json describes."""

    def __init__(self, model):
        self.kind = model.get("model_type", "logistic")
        self.excluded = [FEATURE_NAMES.index(f) for f in model.get("excluded_features", [])]
        if self.kind == "lgbm":
            import lightgbm
            import numpy
            self.numpy = numpy
            self.booster = lightgbm.Booster(model_str=model["lgbm_model"])
            self.booster.params["num_threads"] = 1   # prediction parallelism comes from workers
        else:
            self.weights = model["weights"]

    def score(self, rows):
        if not rows:
            return []
        if self.excluded:
            rows = [mask(row, self.excluded) for row in rows]
        if self.kind == "lgbm":
            return self.booster.predict(self.numpy.asarray(rows, dtype=self.numpy.float32),
                                        num_threads=1).tolist()
        return [probability(self.weights, row) for row in rows]


def select(scored, threshold, threshold_extra=None):
    """Matches for one anchor: the most likely candidate if it reaches `threshold`,
    plus any other candidate reaching `threshold_extra` (multi-match businesses)."""
    threshold_extra = threshold if threshold_extra is None else threshold_extra
    if not scored:
        return set()
    top_id, top_p = max(scored, key=lambda item: (item[1], item[0]))
    chosen = {target for target, p in scored if p >= threshold_extra and target != top_id}
    return chosen | {top_id} if top_p >= threshold else set()


def assign(predictions, probabilities, claims=()):
    """Each S2/S3 record belongs to at most one S1 business (true in the training labels), so a
    record predicted for several S1 businesses is kept only for the most probable one.
    `claims` adds (anchor, target, p) predictions from S1 businesses outside `predictions`."""
    best = {}
    for anchor, targets in predictions.items():
        for target in targets:
            p = probabilities[anchor][target]
            if target not in best or (p, anchor) > best[target]:
                best[target] = (p, anchor)
    for anchor, target, p in claims:
        if target in best and (p, anchor) > best[target]:
            best[target] = (p, anchor)
    return {anchor: {t for t in targets if best[t][1] == anchor} for anchor, targets in predictions.items()}
