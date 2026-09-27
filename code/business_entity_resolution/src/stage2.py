"""Stage 2: re-score every plausible candidate with context the pair model cannot see.

The pair model (stage 1) judges each (business, record) pair mostly on its own. Stage 2 is a
second small LightGBM that sees, for each pair with stage-1 probability >= FLOOR:

* within the business: the pair's probability, its rank, its gap to the best candidate, the best
  competing candidate, how many candidates are strong, how many were retrieved;
* twins: how similar the record is to the business's other confident candidates (an S3 copy
  of an S2 record that already matches);
* across businesses: the best probability any OTHER S1 business gives the same record, and the
  margin over it (every record belongs to at most one business);
* a few strong stage-1 pair features.

It is trained on out-of-fold stage-1 probabilities only, its thresholds are chosen by
cross-fitting on dev (per country when a country has enough dev businesses; unseen countries
use the global thresholds), and it is scored once on the audit businesses.
"""
import math

from .blocking.blocking import overlap
from .evaluate import entity_score, macro_score
from .features import FEATURE_NAMES
from .model import select

FLOOR = 0.02            # pairs below this stage-1 probability are never matched by stage 2
MIN_COUNTRY_DEV = 500   # a country gets its own thresholds only with this many dev businesses
MIN_COUNTRY_GAIN = 0.001  # ... and only if they beat the global thresholds on it by this much
COUNTRY_RANGE = 0.15      # ... and stay within this distance of the global thresholds
BASE = ["name_exact", "core_exact", "name_jaccard", "name_sequence", "name_trigrams", "address_jaccard",
        "address_sequence", "number_jaccard", "number_conflict", "skeleton_jaccard", "state_match",
        "state_conflict", "candidate_from_s3", "evidence_specificity", "found_by_address", "found_by_name",
        "retrieval_score"]
BASE_IDX = [FEATURE_NAMES.index(n) for n in BASE]
LOCAL = ["p", "rank", "is_top", "gap_to_top", "best_other", "n_over_50", "n_over_80", "n_scored",
         "n_candidates", "twin_similarity", "twin_name", "twin_address", "twin_p", "twin_other_source"]
GLOBAL = ["rival_p", "margin_over_rival"]
NAMES = ["s1_" + n for n in BASE] + LOCAL + GLOBAL
# Stage 2 starts from the stage-1 log-odds (init_score) and only learns corrections, with strong
# regularisation, so with no useful context it reproduces stage 1. Monotone constraints: a higher
# stage-1 probability or margin over rivals never lowers the score; a stronger rival never raises it.
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
          "seed": 2026, "deterministic": True, "verbose": -1,
          "monotone_constraints": [0] * (len(NAMES) - 2 - len(LOCAL)) + [1] + [0] * (len(LOCAL) - 1) + [-1, 1],
          "monotone_constraints_method": "advanced"}
ROUNDS = 200


def local_features(scored, rows, base, n_candidates):
    """scored: [(record, p)] for one business; rows: {record: prepared row}; base: {record:
    stage-1 feature vector}. Returns [(record, p, features)] for pairs with p >= FLOOR; the
    cross-business features are appended later (they need every business's scores)."""
    kept = sorted(((t, p) for t, p in scored if p >= FLOOR), key=lambda item: (-item[1], item[0]))
    if not kept:
        return []
    probs = [p for _, p in kept]
    top = probs[0]
    strong = [(u, p) for u, p in kept if p >= 0.5]
    n50, n80 = sum(p >= 0.5 for p in probs), sum(p >= 0.8 for p in probs)
    out = []
    for rank, (t, p) in enumerate(kept):
        best_other = (probs[1] if len(probs) > 1 else 0.0) if rank == 0 else top
        twin = (0.0, 0.0, 0.0, 0.0, 0.0)
        for u, pu in strong:
            if u == t or u not in rows or t not in rows:
                continue
            name = overlap(rows[t]["core"], rows[u]["core"])
            address = overlap(rows[t]["address"], rows[u]["address"])
            if (name + address) / 2 > twin[0]:
                twin = ((name + address) / 2, name, address, pu, float(u[:2] != t[:2]))
        out.append((t, p, [base[t][i] for i in BASE_IDX] + [
            p, min(rank, 10) / 10, float(rank == 0), top - p, best_other, min(n50, 10) / 10,
            min(n80, 10) / 10, min(len(kept), 20) / 20, min(n_candidates, 200) / 200, *twin]))
    return out


class Claims:
    """The two most probable claimants of every record, to find the best OTHER claimant."""

    def __init__(self):
        self.top = {}

    def add(self, anchor, target, p):
        best = self.top.get(target)
        if best is None:
            self.top[target] = [(p, anchor)]
        elif len(best) == 1 or p > best[1][0]:
            best.append((p, anchor))
            best.sort(reverse=True)
            del best[2:]

    def rival(self, anchor, target):
        for p, other in self.top.get(target, ()):
            if other != anchor:
                return p
        return 0.0


def full_features(anchor, target, p, local, claims):
    rival = claims.rival(anchor, target)
    return local + [rival, p - rival]


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


P_INDEX = NAMES.index("p")


VARIANTS = {"stage2": [], "stage2_norival": GLOBAL}   # name -> features switched off


def mask(features, drop):
    if not drop:
        return features
    features = list(features)
    for i in drop:
        features[i] = 0.0
    return features


def fit(examples, threads=4, drop=()):
    import lightgbm
    import numpy
    drop = [NAMES.index(n) for n in drop]
    x = numpy.asarray([mask(f, drop) for f, _ in examples], dtype=numpy.float64)
    y = numpy.asarray([label for _, label in examples], dtype=numpy.float64)
    if len(set(y.tolist())) < 2:
        raise ValueError("Stage 2 needs both matching and non-matching pairs")
    init = numpy.asarray([logit(f[P_INDEX]) for f, _ in examples])
    booster = lightgbm.train({**PARAMS, "num_threads": max(1, threads)},
                             lightgbm.Dataset(x, y, feature_name=NAMES, init_score=init), num_boost_round=ROUNDS)
    return booster.model_to_string()


class Scorer:
    def __init__(self, model_text, drop=()):
        import lightgbm
        import numpy
        self.numpy = numpy
        self.booster = lightgbm.Booster(model_str=model_text)
        self.drop = [NAMES.index(n) for n in drop]

    def score(self, rows, threads=1):
        if not rows:
            return []
        raw = self.booster.predict(self.numpy.asarray([mask(r, self.drop) for r in rows], dtype=self.numpy.float64),
                                   raw_score=True,
                                   num_threads=threads).tolist()
        return [1 / (1 + math.exp(-max(-40.0, min(40.0, r + logit(row[P_INDEX]))))) for r, row in zip(raw, rows)]


def search_thresholds(truth, scored, near=None):
    """(macro F0.5, top threshold, extra threshold) on labelled businesses; coarse grid, then a
    finer one around the best; ties prefer higher thresholds (fewer false positives).
    near=(t, e) limits the search to within COUNTRY_RANGE of those thresholds."""
    def search(grid_top, grid_extra, best):
        for t in grid_top:
            for e in grid_extra:
                value = macro_score(truth, {i: select(scored.get(i, []), t, e) for i in truth})
                if value > best[0] or (value == best[0] and (t, e) > best[1:]):
                    best = (value, t, e)
        return best
    grid = [i / 20 for i in range(21)]
    if near:
        allowed = lambda c: [g for g in grid if abs(g - c) <= COUNTRY_RANGE + 1e-9]
        best = search(allowed(near[0]), allowed(near[1]), (-1.0, 1.0, 1.0))
    else:
        best = search(grid, grid, (-1.0, 1.0, 1.0))
    fine = lambda c: [round(c + i / 100, 2) for i in range(-5, 6) if 0 <= c + i / 100 <= 1]
    return search(fine(best[1]), fine(best[2]), best)


def choose_thresholds(truth, scored, country_of):
    """Global thresholds, plus per-country ones where a country has enough dev businesses and
    its own thresholds beat the global ones on that country's dev businesses."""
    _, t, e = search_thresholds(truth, scored)
    by_country = {}
    for country in sorted({country_of[i] for i in truth}):
        subset = {i: truth[i] for i in truth if country_of[i] == country}
        if len(subset) < MIN_COUNTRY_DEV:
            continue
        own = search_thresholds(subset, scored, near=(t, e))
        base = macro_score(subset, {i: select(scored.get(i, []), t, e) for i in subset})
        if own[0] > base + MIN_COUNTRY_GAIN:
            by_country[country] = [own[1], own[2]]
    return {"threshold": t, "threshold_extra": e, "by_country": by_country}


def decide(scored, country_of, thresholds, assignment=True):
    """scored: {anchor: [(record, q)]} stage-2 probabilities. Per-business selection with the
    business's country thresholds, then each record kept only for its most probable claimant."""
    picked, prob = {}, {}
    for anchor, pairs in scored.items():
        t, e = thresholds["by_country"].get(country_of.get(anchor),
                                            [thresholds["threshold"], thresholds["threshold_extra"]])
        picked[anchor] = select(pairs, t, e)
        prob[anchor] = dict(pairs)
    if not assignment:
        return picked
    best = {}
    for anchor, targets in picked.items():
        for target in targets:
            key = (prob[anchor][target], anchor)
            if target not in best or key > best[target]:
                best[target] = key
    return {a: {t for t in targets if best[t][1] == a} for a, targets in picked.items()}


def train_and_measure(dev_truth, audit_truth, fold_of, country_of, stage1, rows, base, n_candidates,
                      outside_rivals, threads):
    """stage1: {anchor: [(record, p)]} (dev out-of-fold, audit from the final model).
    Trains every variant in VARIANTS. Returns ({variant: model dict for model.json},
    {variant: metrics}, per-business audit scores)."""
    claims = Claims()
    for anchor, pairs in stage1.items():
        for t, p in pairs:
            if p >= FLOOR:   # prediction saves only these, so rivals are counted the same way
                claims.add(anchor, t, p)
    for t, p in outside_rivals.items():
        if p >= FLOOR:
            claims.add("\x00outside", t, p)
    data = {}
    for anchor, pairs in stage1.items():
        data[anchor] = [(t, full_features(anchor, t, p, f, claims))
                        for t, p, f in local_features(pairs, rows, base[anchor], n_candidates[anchor])]
    truth = {**dev_truth, **audit_truth}
    examples = lambda ids: [(f, int(t in truth[a])) for a in ids for t, f in data[a]]

    def scores(text, ids, drop):
        scorer = Scorer(text, drop)
        out = {}
        for a in ids:
            q = scorer.score([f for _, f in data[a]], threads)
            out[a] = list(zip([t for t, _ in data[a]], q))
        return out

    models, metrics, per_anchor = {}, {}, {}
    for variant, drop in VARIANTS.items():
        dev_q = {}
        for k in sorted(set(fold_of.values())):
            train_ids = [a for a, f in fold_of.items() if f != k]
            dev_q.update(scores(fit(examples(train_ids), threads, drop), [a for a, f in fold_of.items() if f == k],
                                drop))
        thresholds = choose_thresholds(dev_truth, dev_q, country_of)
        final = fit(examples(list(fold_of)), threads, drop)
        audit_q = scores(final, sorted(audit_truth), drop)
        audit_pred = decide(audit_q, country_of, thresholds)
        audit_global = decide(audit_q, country_of, {**thresholds, "by_country": {}})
        dev_pred = decide(dev_q, country_of, thresholds, assignment=False)
        metrics[variant] = {
            "thresholds": thresholds, "dev_oof": macro_score(dev_truth, dev_pred),
            "audit": macro_score(audit_truth, audit_pred),
            "audit_global_thresholds": macro_score(audit_truth, audit_global),
            "audit_by_country": {c: macro_score({i: audit_truth[i] for i in audit_truth if country_of[i] == c},
                                                audit_pred) for c in sorted({country_of[i] for i in audit_truth})},
            "pairs": sum(len(v) for v in data.values())}
        per_anchor[f"audit_{variant}"] = {i: entity_score(audit_truth[i], audit_pred[i]) for i in sorted(audit_truth)}
        per_anchor[f"audit_{variant}_global"] = {i: entity_score(audit_truth[i], audit_global[i])
                                                 for i in sorted(audit_truth)}
        models[variant] = {"model": final, "names": NAMES, "drop": list(drop), "floor": FLOOR, **thresholds}
    return models, metrics, per_anchor
