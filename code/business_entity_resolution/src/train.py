"""Train and validate a reproducible baseline. Run from the pipeline directory."""
import argparse
import json
from collections import Counter
import multiprocessing
import random
from pathlib import Path

from .blocking.candidate_generation import CandidateIndex
from .blocking.blocking import keys
from .blocking.normalize import prepare
from .config import records, truth_rows, SEED, MAX_CANDIDATES, MAX_POSTINGS
from .evaluate import macro_score
from .features import FEATURE_NAMES, candidate_features
from .model import Scorer, fit, fit_lgbm, lightgbm_available, select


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
        return [(row["entity_id"], candidate_features(row, index.candidates(row, max_candidates, max_postings)))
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
    rng = random.Random(args.seed)
    rng.shuffle(anchors)
    cut = max(1, round(len(anchors) * 0.8))
    training_ids = {row["entity_id"] for row in anchors[:cut]}
    validation_truth = {row["entity_id"]: truth[row["entity_id"]] for row in anchors[cut:]}
    training, validation, all_examples = [], {}, []
    candidate_map = {}
    featurized = featurize_all(args.work_dir / "train.sqlite", anchors, args.max_candidates,
                               args.max_postings, args.workers)
    for id_, pairs in featurized:
        examples = [(features, int(target in truth[id_])) for target, features in pairs]
        all_examples.extend(examples)
        candidate_map[id_] = {target for target, _ in pairs}
        if id_ in training_ids:
            training.extend(examples)
        else:
            validation[id_] = pairs
    def train_model(examples):
        if args.model == "lgbm":
            return {"model_type": "lgbm", "lgbm_model": fit_lgbm(examples)}
        return {"model_type": "logistic", "weights": fit(examples, args.epochs)}

    print(f"Training {args.model} on {len(training):,} pairs", flush=True)
    scorer = Scorer(train_model(training))
    scored = {id_: list(zip([target for target, _ in pairs], scorer.score([f for _, f in pairs])))
              for id_, pairs in validation.items()}
    # Two thresholds: one for the single most likely candidate, one for any extra matches.
    # Coarse grid first, then a finer grid around the best pair; ties prefer higher thresholds.
    def search(grid_top, grid_extra, best):
        for t in grid_top:
            for e in grid_extra:
                score = macro_score(validation_truth, {id_: select(pairs, t, e) for id_, pairs in scored.items()})
                if score > best[0] or (score == best[0] and (t, e) > best[1:]):
                    best = (score, t, e)
        return best
    coarse = [i / 20 for i in range(21)]
    best_score, threshold, threshold_extra = search(coarse, coarse, (-1.0, 1.0, 1.0))
    fine = lambda c: [round(c + i / 100, 2) for i in range(-5, 6) if 0 <= c + i / 100 <= 1]
    best_score, threshold, threshold_extra = search(fine(threshold), fine(threshold_extra),
                                                    (best_score, threshold, threshold_extra))
    predictions = {id_: select(pairs, threshold, threshold_extra) for id_, pairs in scored.items()}
    true_count = sum(len(ids) for ids in validation_truth.values())
    retained = sum(len(ids & candidate_map[id_]) for id_, ids in validation_truth.items())
    metrics = {
        "scope": "SMOKE_ONLY_REDUCED_TARGET_POOL" if args.negative_limit is not None else "full_target_pool_sampled_anchors",
        "sampled_anchors": len(anchors), "validation_anchors": len(validation_truth),
        "model_type": args.model, "training_pairs": len(training), "validation_macro_f0.5": best_score,
        "threshold": threshold, "threshold_extra": threshold_extra, "validation_candidate_recall": retained / true_count if true_count else None,
        "validation_oracle_macro_f0.5": macro_score(validation_truth,
            {id_: ids & candidate_map[id_] for id_, ids in validation_truth.items()}),
        "validation_by_country": {}, "seed": args.seed,
        "note": "Threshold tuned on this holdout; use a separate holdout for an unbiased final estimate. "
                "Reduced target pools are not representative of full-data quality."
    }
    for country in sorted({row["country"] for row in anchors[cut:]}):
        subset = {row["entity_id"]: truth[row["entity_id"]] for row in anchors[cut:] if row["country"] == country}
        metrics["validation_by_country"][country] = macro_score(subset, predictions)
    # Refit on all sampled anchors after selecting the threshold; no test labels used.
    print(f"Refitting on all {len(all_examples):,} pairs", flush=True)
    model = {"version": 2, "features": FEATURE_NAMES, **train_model(all_examples),
             "threshold": threshold, "threshold_extra": threshold_extra,
             "max_candidates": args.max_candidates,
             "max_postings": args.max_postings, "seed": args.seed,
             "training_scope": metrics["scope"], "license": "MIT"}
    (args.work_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    # For each miss, say whether blocking never retrieved it or the classifier rejected it,
    # and for blocking misses, why: no shared key, shared keys all too common, or cut by the cap.
    probabilities = {id_: dict(pairs) for id_, pairs in scored.items()}
    anchor_rows = {row["entity_id"]: row for row in anchors}
    not_retrieved = {t: id_ for id_, ids in validation_truth.items() for t in ids - candidate_map[id_]}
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
    for id_, ids in validation_truth.items():
        if predictions[id_] == ids:
            continue
        missed = ids - predictions[id_]
        errors.append({"source1_entity_id": id_,
                       "false_positives": sorted(predictions[id_] - ids),
                       "false_negatives": sorted(missed),
                       "missed_not_retrieved": {t: reasons.get(t, "") for t in sorted(missed - candidate_map[id_])},
                       "missed_rejected": {t: round(probabilities[id_][t], 3) for t in sorted(missed & candidate_map[id_])},
                       "wrong_probability": {t: round(probabilities[id_][t], 3) for t in sorted(predictions[id_] - ids)}})
    (args.work_dir / "validation_errors.json").write_text(json.dumps(errors[:200], indent=2, ensure_ascii=False) + "\n")
    lost = sum(len(e["false_negatives"]) for e in errors)
    not_retrieved = sum(len(e["missed_not_retrieved"]) for e in errors)
    metrics["missed_matches"] = {"total": lost, "not_retrieved_by_blocking": not_retrieved,
                                 "retrieved_but_rejected": lost - not_retrieved,
                                 "not_retrieved_reasons": dict(Counter(reasons.values()))}
    (args.work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
