"""Record-level ownership decisions.

In the training labels every S2/S3 record belongs to at most one S1 business, and about three
quarters of all records belong to one. So besides asking "which records match this business?"
(per-business thresholds), ask "which business owns this record?":

1. Base: per-business selection (model thresholds), then each record kept only for its most
   probable claimant (global assignment).
2. Ownership additions: a record NOT selected by the base rule is added to business A when A is
   its most probable claimant, with probability >= tau (tau_empty if A has no match yet,
   tau_more if it has one) and a margin >= delta over the runner-up claimant, including rival
   S1 businesses outside the evaluated set.

Setting tau_empty = tau_more = 1.01 disables additions and reproduces the base exactly.
"""
from .evaluate import entity_score, macro_score
from .model import select

DISABLED = {"tau_empty": 1.01, "tau_more": 1.01, "delta": 0.0}


def claimants(scored, rival_best):
    """For every record: (best probability, best claimant, runner-up probability)."""
    table = {}
    for anchor, pairs in scored.items():
        for target, p in pairs:
            table.setdefault(target, []).append((p, anchor))
    for target, p in rival_best.items():
        table.setdefault(target, []).append((p, "\x00rival"))
    out = {}
    for target, claims in table.items():
        claims.sort(reverse=True)
        out[target] = (claims[0][0], claims[0][1], claims[1][0] if len(claims) > 1 else 0.0)
    return out


def decide(scored, threshold, threshold_extra, params, owners=None, rival_best=None):
    """scored: {anchor: [(record, p)]}. Returns {anchor: set(records)}."""
    owners = owners if owners is not None else claimants(scored, rival_best or {})
    base = {a: select(pairs, threshold, threshold_extra) for a, pairs in scored.items()}
    out = {a: {t for t in chosen if owners[t][1] == a} for a, chosen in base.items()}
    tau_empty, tau_more, delta = params["tau_empty"], params["tau_more"], params["delta"]
    if min(tau_empty, tau_more) > 1:
        return out
    for anchor, pairs in scored.items():
        tau = tau_more if out[anchor] else tau_empty
        extra = {t for t, p in pairs
                 if t not in out[anchor] and owners[t][1] == anchor and p >= tau and p - owners[t][2] >= delta}
        out[anchor] |= extra
    return out


def tune(truth, scored, threshold, threshold_extra, rival_best):
    """Grid-search the ownership parameters on labelled businesses; ties keep the more
    conservative setting (higher taus, larger margin). Only businesses the rule can change are
    re-scored, so the search is fast."""
    owners = claimants(scored, rival_best)
    base = decide(scored, threshold, threshold_extra, DISABLED, owners)
    base_scores = {a: entity_score(truth[a], base[a]) for a in truth}
    base_total = sum(base_scores.values())
    eligible = {}
    for anchor, pairs in scored.items():
        options = [(p, p - owners[t][2], t) for t, p in pairs
                   if t not in base[anchor] and owners[t][1] == anchor and p >= 0.1]
        if options:
            eligible[anchor] = options
    n = len(truth)
    best = (base_total / n, DISABLED)
    taus = [round(0.05 * i, 2) for i in range(2, 21)]
    for delta in (0.0, 0.1, 0.2, 0.3, 0.5):
        for tau_more in taus:
            for tau_empty in taus:
                if tau_empty < tau_more:
                    continue   # adding the first match must never be easier than adding another
                total = base_total
                for anchor, options in eligible.items():
                    tau = tau_more if base[anchor] else tau_empty
                    extra = {t for p, margin, t in options if p >= tau and margin >= delta}
                    if extra:
                        total += entity_score(truth[anchor], base[anchor] | extra) - base_scores[anchor]
                params = {"tau_empty": tau_empty, "tau_more": tau_more, "delta": delta}
                key = (total / n, tau_empty, tau_more, delta)
                if key > (best[0], best[1]["tau_empty"], best[1]["tau_more"], best[1]["delta"]):
                    best = (total / n, params)
    return best[1], best[0], base_total / n
