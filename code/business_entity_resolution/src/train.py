"""Train and validate a reproducible baseline. Run from the pipeline directory."""
import argparse
import json
import random
from pathlib import Path

from .blocking.candidate_generation import CandidateIndex
from .blocking.normalize import prepare
from .config import records, truth_rows, SEED, MAX_CANDIDATES, MAX_POSTINGS
from .evaluate import macro_score
from .features import FEATURE_NAMES, candidate_features
from .model import Scorer, fit, fit_lgbm, lightgbm_available, select


def sample_anchors(path, count):
    rng = random.Random(SEED)
    sample = []
    for i, row in enumerate(records(path)):
        if i < count:
            sample.append(row)
        else:
            j = rng.randrange(i + 1)
            if j < count:
                sample[j] = row
    return [prepare(row) for row in sample]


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
    if min(args.max_anchors, args.max_candidates, args.max_postings, args.epochs) <= 0:
        parser.error("Counts must be positive")
    if args.negative_limit is not None and args.negative_limit < 0:
        parser.error("negative-limit must be nonnegative")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    train = args.data_dir / "train"
    anchors = sample_anchors(train / "train_source1.tsv", args.max_anchors)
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
                                 keep_ids=keep, negative_limit=args.negative_limit)
    rng = random.Random(SEED)
    rng.shuffle(anchors)
    cut = max(1, round(len(anchors) * 0.8))
    training_ids = {row["entity_id"] for row in anchors[:cut]}
    validation_truth = {row["entity_id"]: truth[row["entity_id"]] for row in anchors[cut:]}
    training, validation, all_examples = [], {}, []
    candidate_map = {}
    for i, row in enumerate(anchors):
        id_ = row["entity_id"]
        candidates = index.candidates(row, args.max_candidates, args.max_postings)
        pairs = candidate_features(row, candidates)
        examples = [(features, int(target in truth[id_])) for target, features in pairs]
        all_examples.extend(examples)
        candidate_map[id_] = {target for target, _ in pairs}
        if id_ in training_ids:
            training.extend(examples)
        else:
            validation[id_] = pairs
        if (i + 1) % 250 == 0:
            print(f"Featurized {i + 1:,}/{len(anchors):,} anchors", flush=True)
    index.close()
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
        "validation_by_country": {}, "seed": SEED,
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
             "max_postings": args.max_postings, "seed": SEED,
             "training_scope": metrics["scope"], "license": "MIT"}
    (args.work_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    # For each miss, say whether blocking never retrieved it or the classifier rejected it.
    probabilities = {id_: dict(pairs) for id_, pairs in scored.items()}
    errors = []
    for id_, ids in validation_truth.items():
        if predictions[id_] == ids:
            continue
        missed = ids - predictions[id_]
        errors.append({"source1_entity_id": id_,
                       "false_positives": sorted(predictions[id_] - ids),
                       "false_negatives": sorted(missed),
                       "missed_not_retrieved": sorted(missed - candidate_map[id_]),
                       "missed_rejected": {t: round(probabilities[id_][t], 3) for t in sorted(missed & candidate_map[id_])},
                       "wrong_probability": {t: round(probabilities[id_][t], 3) for t in sorted(predictions[id_] - ids)}})
    (args.work_dir / "validation_errors.json").write_text(json.dumps(errors[:200], indent=2, ensure_ascii=False) + "\n")
    lost = sum(len(e["false_negatives"]) for e in errors)
    not_retrieved = sum(len(e["missed_not_retrieved"]) for e in errors)
    metrics["missed_matches"] = {"total": lost, "not_retrieved_by_blocking": not_retrieved,
                                 "retrieved_but_rejected": lost - not_retrieved}
    (args.work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
