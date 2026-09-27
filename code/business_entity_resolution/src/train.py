"""Train and validate a reproducible baseline. Run from the pipeline directory."""
import argparse
import json
from collections import Counter
import multiprocessing
import os
import pickle
import random
from pathlib import Path

from .blocking.candidate_generation import CandidateIndex
from .blocking.blocking import keys
from .blocking.normalize import prepare
from .config import records, truth_rows, SEED, MAX_CANDIDATES, MAX_POSTINGS
from .evaluate import macro_score
from .features import FEATURE_GROUPS, FEATURE_NAMES, candidate_features
from .competition import competing_claims, rival_probabilities
from .ownership import DISABLED, decide, tune
from .model import Scorer, assign, fit, fit_lgbm, lightgbm_available, mask, select
from . import stage2


def sample_anchors(path, count, seed=SEED):
    rng = random.Random(seed)
    sample = []
    for i, row in enumerate(records(path)):
        if i < count:
            sample.append(row)
        else:
            j = rng.randrange(i + 1)
            if j < count:
                sample[j] = row
    return [prepare(row) for row in sample]


def featurize(job):
    """Candidates and features for a chunk of anchors (runs in a worker when --workers > 1)."""
    index_path, anchors, max_candidates, max_postings = job
    index = CandidateIndex(index_path)
    try:
        return [(row["entity_id"], candidate_features(row, index.candidates(row, max_candidates, max_postings), index.idf()))
                for row in anchors]
    finally:
        index.close()


def featurize_all(index_path, anchors, max_candidates, max_postings, workers):
    size = 250
    jobs = [(index_path, anchors[i:i + size], max_candidates, max_postings) for i in range(0, len(anchors), size)]
    results, done = [], 0
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        for chunk in (pool.imap(featurize, jobs) if pool else map(featurize, jobs)):
            results.extend(chunk)
            done += len(chunk)
            print(f"Featurized {done:,}/{len(anchors):,} anchors", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory containing train/ and test/")
    parser.add_argument("--work-dir", required=True, type=Path, help="Fresh directory for index/model/metrics")
    parser.add_argument("--max-anchors", type=int, default=5000)
    parser.add_argument("--negative-limit", type=int, default=None,
                        help="Smoke test only: retain this many distractors plus sampled anchors' true targets")
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--max-postings", type=int, default=MAX_POSTINGS)
    parser.add_argument("--epochs", type=int, default=20, help="Logistic regression only")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Which businesses are sampled and held out; change it for a fresh, unseen holdout")
    parser.add_argument("--folds", type=int, default=5, help="Out-of-fold models for threshold selection")
    parser.add_argument("--exclude-features", default="components",
                        help="Comma-separated feature names or groups (components, names_min, context, evidence) "
                             "to switch off. Default: components (no measured gain on real data). Pass '' for none.")
    parser.add_argument("--ownership", type=int, choices=[0, 1], default=1,
                        help="Tune and measure record-level ownership decisions (needs --competition 1)")
    parser.add_argument("--competition", type=int, choices=[0, 1], default=1,
                        help="Simulate test-time global assignment against rival S1 businesses (1 = on)")
    parser.add_argument("--stage2", type=int, choices=[0, 1], default=1,
                        help="Train and measure the stage-2 context re-scorer (needs LightGBM and --competition 1)")
    parser.add_argument("--workers", type=int, default=1,
                        help="CPU cores for index building and featurization (results are identical)")
    parser.add_argument("--model", choices=["auto", "lgbm", "logistic"], default="auto",
                        help="auto = LightGBM when installed, otherwise logistic regression")
    args = parser.parse_args()
    if args.model == "auto":
        args.model = "lgbm" if lightgbm_available() else "logistic"
        if args.model == "logistic":
            print("NOTE: LightGBM not installed (pip install lightgbm); using logistic regression", flush=True)
    elif args.model == "lgbm" and not lightgbm_available():
        parser.error("LightGBM is not installed: pip install lightgbm (or use --model logistic)")
    print(f"Classifier: {args.model}", flush=True)
    excluded = []
    for item in filter(None, (x.strip() for x in args.exclude_features.split(","))):
        names = FEATURE_GROUPS.get(item, [item])
        unknown = [n for n in names if n not in FEATURE_NAMES]
        if unknown:
            parser.error(f"Unknown feature(s) or group: {unknown}")
        excluded.extend(n for n in names if n not in excluded)
    if excluded:
        print(f"Ablation: switched off {len(excluded)} features: {', '.join(excluded)}", flush=True)
    excluded_idx = [FEATURE_NAMES.index(n) for n in excluded]
    if min(args.max_anchors, args.max_candidates, args.max_postings, args.epochs, args.workers) <= 0:
        parser.error("Counts must be positive")
    if args.negative_limit is not None and args.negative_limit < 0:
        parser.error("negative-limit must be nonnegative")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    train = args.data_dir / "train"
    anchors = sample_anchors(train / "train_source1.tsv", args.max_anchors, args.seed)
    if len(anchors) < 10:
        raise ValueError("Need at least 10 Source 1 records for a grouped holdout")
    selected = {row["entity_id"] for row in anchors}
    truth = {id_: ids for id_, ids in truth_rows(train / "train_ground_truth.tsv") if id_ in selected}
    if set(truth) != selected:
        raise ValueError("Missing ground truth for sampled anchors")
    keep = set().union(*truth.values())
    print(f"Sampled {len(anchors):,} anchors; {len(keep):,} true targets", flush=True)
    index = CandidateIndex.build(args.work_dir / "train.sqlite",
                                 [train / f"train_source{s}.tsv" for s in (2, 3)],
                                 keep_ids=keep, negative_limit=args.negative_limit, workers=args.workers)
    index.close()
    # Evaluation protocol: 20% of sampled businesses form an AUDIT set that no decision ever
    # sees (its errors are not written out). The other 80% (DEV) get out-of-fold probabilities
    # from K models, each trained without that fold; thresholds are chosen on those. The final
    # model is trained on all DEV pairs and scored once on AUDIT: the honest estimate.
    rng = random.Random(args.seed)
    rng.shuffle(anchors)
    cut = max(1, round(len(anchors) * 0.8))
    dev_rows, audit_rows = anchors[:cut], anchors[cut:]
    folds = max(2, min(args.folds, len(dev_rows) // 10 or 2))
    fold_of = {row["entity_id"]: i % folds for i, row in enumerate(dev_rows)}
    audit_ids = {row["entity_id"] for row in audit_rows}
    featurized = featurize_all(args.work_dir / "train.sqlite", anchors, args.max_candidates,
                               args.max_postings, args.workers)
    pairs_of = dict(featurized)
    candidate_map = {id_: {t for t, _ in pairs} for id_, pairs in featurized}
    if excluded_idx:
        featurized = [(id_, [(t, mask(f, excluded_idx)) for t, f in pairs]) for id_, pairs in featurized]
    pairs_of = dict(featurized)
    examples_of = {id_: [(f, int(t in truth[id_])) for t, f in pairs] for id_, pairs in featurized}

    def train_model(ids):
        examples = [ex for id_ in ids for ex in examples_of[id_]]
        if args.model == "lgbm":
            return {"model_type": "lgbm", "lgbm_model": fit_lgbm(examples, args.workers)}, len(examples)
        return {"model_type": "logistic", "weights": fit(examples, args.epochs)}, len(examples)

    def score(model, ids):
        scorer = Scorer(model)
        return {id_: list(zip([t for t, _ in pairs_of[id_]], scorer.score([f for _, f in pairs_of[id_]])))
                for id_ in ids}

    scored = {}
    for k in range(folds):
        train_ids = [id_ for id_, f in fold_of.items() if f != k]
        model_k, n = train_model(train_ids)
        print(f"Fold {k + 1}/{folds}: trained {args.model} on {n:,} pairs", flush=True)
        scored.update(score(model_k, [id_ for id_, f in fold_of.items() if f == k]))
    dev_truth = {id_: truth[id_] for id_ in fold_of}
    audit_truth = {id_: truth[id_] for id_ in audit_ids}

    # Two thresholds: one for the single most likely candidate, one for any extra matches.
    # Coarse grid first, then a finer grid around the best pair; ties prefer higher thresholds.
    def search(grid_top, grid_extra, best):
        for t in grid_top:
            for e in grid_extra:
                value = macro_score(dev_truth, {id_: select(pairs, t, e) for id_, pairs in scored.items()})
                if value > best[0] or (value == best[0] and (t, e) > best[1:]):
                    best = (value, t, e)
        return best
    grid = [i / 20 for i in range(21)]
    dev_score, threshold, threshold_extra = search(grid, grid, (-1.0, 1.0, 1.0))
    fine = lambda c: [round(c + i / 100, 2) for i in range(-5, 6) if 0 <= c + i / 100 <= 1]
    dev_score, threshold, threshold_extra = search(fine(threshold), fine(threshold_extra),
                                                   (dev_score, threshold, threshold_extra))
    dev_pred = {id_: select(pairs, threshold, threshold_extra) for id_, pairs in scored.items()}

    final, n_final = train_model(list(fold_of))
    print(f"Final model: {args.model} on {n_final:,} dev pairs", flush=True)
    audit_scored = score(final, sorted(audit_ids))
    audit_pred = {id_: select(pairs, threshold, threshold_extra) for id_, pairs in audit_scored.items()}
    audit_prob = {id_: dict(pairs) for id_, pairs in audit_scored.items()}
    model = {"version": 2, "features": FEATURE_NAMES, **final, "excluded_features": excluded,
             "threshold": threshold, "threshold_extra": threshold_extra,
             "max_candidates": args.max_candidates, "max_postings": args.max_postings, "seed": args.seed,
             "training_scope": "SMOKE_ONLY_REDUCED_TARGET_POOL" if args.negative_limit is not None
             else "full_target_pool_sampled_anchors", "license": "MIT"}
    (args.work_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n")

    # Global assignment: a record claimed by several S1 businesses stays with the most probable.
    # Within the audit sample, then against other S1 businesses from the whole S1 file.
    assigned = assign(audit_pred, audit_prob)
    claims, rivals = [], 0
    if args.competition and audit_rows:
        wanted = {t for targets in audit_pred.values() for t in targets}
        index = CandidateIndex(args.work_dir / "train.sqlite")
        target_rows = {}
        for row in audit_rows:
            for cand in index.candidates(row, args.max_candidates, args.max_postings):
                if cand["entity_id"] in wanted:
                    target_rows[cand["entity_id"]] = cand
        index.close()
        print(f"Competition: scanning all S1 records for rival claims on {len(target_rows):,} predicted records",
              flush=True)
        claims, rivals = competing_claims(train / "train_source1.tsv", args.work_dir / "train.sqlite", model,
                                          target_rows, audit_ids, args.workers)
        assigned = assign(audit_pred, audit_prob, claims)

    # Record-level ownership: every record has at most one owner, so a plausible record whose most
    # probable claimant is this business can be accepted below the per-business threshold.
    # Rivals come from the whole S1 file; tuned on dev (out-of-fold), measured once on audit.
    ownership = None
    use_stage2 = bool(args.stage2 and args.competition and audit_rows and args.model == "lgbm")
    if args.stage2 and not use_stage2:
        print("Stage 2 skipped: it needs --model lgbm and --competition 1", flush=True)
    rival_best, all_rows = {}, {}
    if (args.competition and args.ownership or use_stage2) and audit_rows:
        every = list(scored.values()) + list(audit_scored.values())
        plausible = {t for pairs in every for t, p in pairs if p >= 0.1}
        wanted_rows = plausible | ({t for pairs in every for t, p in pairs if p >= stage2.FLOOR} if use_stage2 else set())
        index = CandidateIndex(args.work_dir / "train.sqlite")
        all_rows = index.rows_by_id(wanted_rows)
        index.close()
        target_rows = {t: all_rows[t] for t in plausible if t in all_rows}
        print(f"Rivals: scoring rival S1 businesses for {len(target_rows):,} plausible records", flush=True)
        rival_best, n_rivals = rival_probabilities(train / "train_source1.tsv", args.work_dir / "train.sqlite",
                                                   model, target_rows, set(truth), args.workers)
    if args.competition and args.ownership and audit_rows:
        params, dev_own, dev_base = tune(dev_truth, scored, threshold, threshold_extra, rival_best)
        audit_base_pred = decide(audit_scored, threshold, threshold_extra, DISABLED, rival_best=rival_best)
        audit_own_pred = decide(audit_scored, threshold, threshold_extra, params, rival_best=rival_best)
        ownership = {"params": params, "rival_s1_scored": n_rivals, "plausible_records": len(target_rows),
                     "dev_base": dev_base, "dev_tuned": dev_own,
                     "audit_base": macro_score(audit_truth, audit_base_pred),
                     "audit_ownership": macro_score(audit_truth, audit_own_pred),
                     "matches_added_on_audit": sum(len(audit_own_pred[i] - audit_base_pred[i]) for i in audit_truth)}
        model["ownership"] = params
        (args.work_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n")

    # Stage 2: re-score plausible pairs with business-level, twin and rival context (src/stage2.py).
    stage2_metrics, stage2_scores = None, {}
    if use_stage2:
        print("Stage 2: training the context re-scorer on out-of-fold probabilities", flush=True)
        country_of_all = {row["entity_id"]: row["country"] for row in anchors}
        base = {a: {t: f for t, f in pairs_of[a]} for a in truth}
        if os.environ.get("STAGE2_DUMP"):   # debugging: save the inputs to iterate on stage 2 offline
            with open(os.environ["STAGE2_DUMP"], "wb") as dump:
                pickle.dump((dev_truth, audit_truth, fold_of, country_of_all, {**scored, **audit_scored},
                             all_rows, base, {a: len(pairs_of[a]) for a in truth}, rival_best), dump)
        try:
            s2_model, stage2_metrics, stage2_scores = stage2.train_and_measure(
                dev_truth, audit_truth, fold_of, country_of_all, {**scored, **audit_scored}, all_rows, base,
                {a: len(pairs_of[a]) for a in truth}, rival_best, args.workers)
        except ValueError as error:   # e.g. a tiny sample with no matching pair in some fold
            print(f"Stage 2 skipped: {error}", flush=True)
        else:
            model.update(s2_model)   # "stage2" and "stage2_norival"
            (args.work_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n")
            for variant, m in stage2_metrics.items():
                print(f"{variant}: dev {m['dev_oof']:.4f} | audit {m['audit']:.4f}", flush=True)

    def summary(truth_, pred_):
        return {"macro_f0.5": macro_score(truth_, pred_),
                "by_country": {c: macro_score({i: truth_[i] for i in truth_ if country_of[i] == c}, pred_)
                               for c in sorted({country_of[i] for i in truth_})}}
    country_of = {row["entity_id"]: row["country"] for row in anchors}

    def recall(truth_):
        total = sum(len(ids) for ids in truth_.values())
        return sum(len(ids & candidate_map[i]) for i, ids in truth_.items()) / total if total else None

    oracle = lambda truth_: macro_score(truth_, {i: ids & candidate_map[i] for i, ids in truth_.items()})
    audit = summary(audit_truth, audit_pred)
    audit_assigned = summary(audit_truth, assigned)
    metrics = {
        "scope": model["training_scope"], "sampled_anchors": len(anchors), "seed": args.seed,
        "model_type": args.model, "folds": folds, "excluded_features": excluded, "dev_anchors": len(dev_truth), "audit_anchors": len(audit_truth),
        "threshold": threshold, "threshold_extra": threshold_extra,
        "dev_oof_macro_f0.5": dev_score,
        "audit_macro_f0.5": audit["macro_f0.5"], "audit_by_country": audit["by_country"],
        "audit_macro_f0.5_assigned": audit_assigned["macro_f0.5"],
        "audit_by_country_assigned": audit_assigned["by_country"],
        "assignment": {"rival_s1_scored": rivals, "rival_claims": len(claims),
                       "matches_removed": sum(len(audit_pred[i] - assigned[i]) for i in audit_pred)},
        "ownership": ownership,
        "stage2": stage2_metrics,
        "dev_candidate_recall": recall(dev_truth), "audit_candidate_recall": recall(audit_truth),
        "dev_oracle_macro_f0.5": oracle(dev_truth), "audit_oracle_macro_f0.5": oracle(audit_truth),
        # Kept for tools that read the old names: these are the honest AUDIT values.
        "validation_macro_f0.5": audit["macro_f0.5"], "validation_candidate_recall": recall(audit_truth),
        "validation_oracle_macro_f0.5": oracle(audit_truth),
        "note": "Thresholds chosen on dev out-of-fold predictions; audit anchors are never used for any "
                "decision and their errors are not written out. Reduced target pools are easier than the full pool.",
    }
    from .evaluate import entity_score
    (args.work_dir / "anchor_scores.json").write_text(json.dumps({
        "seed": args.seed,
        "dev_oof": {i: entity_score(dev_truth[i], dev_pred[i]) for i in sorted(dev_truth)},
        "audit": {i: entity_score(audit_truth[i], audit_pred[i]) for i in sorted(audit_truth)},
        "audit_assigned": {i: entity_score(audit_truth[i], assigned[i]) for i in sorted(audit_truth)},
        **({"audit_base_rivals": {i: entity_score(audit_truth[i], audit_base_pred[i]) for i in sorted(audit_truth)},
            "audit_ownership": {i: entity_score(audit_truth[i], audit_own_pred[i]) for i in sorted(audit_truth)}}
           if ownership else {}),
        **stage2_scores,
    }) + "\n")

    # Error analysis uses DEV (out-of-fold) errors only. For each miss: rejected (with its
    # probability) or not retrieved, and why: no shared key / keys too common / cut by the cap.
    probabilities = {id_: dict(pairs) for id_, pairs in scored.items()}
    anchor_rows = {row["entity_id"]: row for row in anchors}
    not_retrieved = {t: id_ for id_, ids in dev_truth.items() for t in ids - candidate_map[id_]}
    reasons, found = {}, {}
    if not_retrieved:
        for source in (train / "train_source2.tsv", train / "train_source3.tsv"):
            for raw in records(source):
                if raw["entity_id"] in not_retrieved:
                    found[raw["entity_id"]] = prepare(raw)
        index = CandidateIndex(args.work_dir / "train.sqlite")
        for target, anchor_id in not_retrieved.items():
            if target not in found:
                reasons[target] = "not in index"
                continue
            shared = set(keys(anchor_rows[anchor_id])) & set(keys(found[target]))
            if not shared:
                reasons[target] = "no shared key"
            elif all(n > args.max_postings for n in index.key_sizes(shared, args.max_postings).values()):
                reasons[target] = "shared keys too common"
            else:
                reasons[target] = "cut by candidate limit"
        index.close()
    errors = []
    for id_, ids in dev_truth.items():
        if dev_pred[id_] == ids:
            continue
        missed = ids - dev_pred[id_]
        errors.append({"source1_entity_id": id_, "score_lost": round(1 - entity_score(ids, dev_pred[id_]), 4),
                       "false_positives": sorted(dev_pred[id_] - ids),
                       "false_negatives": sorted(missed),
                       "missed_not_retrieved": {t: reasons.get(t, "") for t in sorted(missed - candidate_map[id_])},
                       "missed_rejected": {t: round(probabilities[id_][t], 3) for t in sorted(missed & candidate_map[id_])},
                       "wrong_probability": {t: round(probabilities[id_][t], 3) for t in sorted(dev_pred[id_] - ids)}})
    errors.sort(key=lambda e: -e["score_lost"])
    (args.work_dir / "validation_errors.json").write_text(json.dumps(errors[:300], indent=2, ensure_ascii=False) + "\n")
    lost = sum(len(e["false_negatives"]) for e in errors)
    not_retrieved_count = sum(len(e["missed_not_retrieved"]) for e in errors)
    metrics["dev_missed_matches"] = {"total": lost, "not_retrieved_by_blocking": not_retrieved_count,
                                     "retrieved_but_rejected": lost - not_retrieved_count,
                                     "not_retrieved_reasons": dict(Counter(reasons.values())),
                                     "wrong_matches": sum(len(e["false_positives"]) for e in errors)}
    (args.work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
