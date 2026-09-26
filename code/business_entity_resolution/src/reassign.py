"""Re-decide a finished prediction with record-level ownership, without re-running the model.

    python3 -m src.reassign --predict-dir artifacts/predict-XXXX/output \
        --params-from artifacts/medium-YYYY --output-dir artifacts/reassigned

Reads all_scores.tsv (every scored pair with p >= 0.02), model_used.json (the thresholds) and
candidate_pairs.tsv from a prediction run, applies the ownership parameters tuned in a training
run (metrics.json -> ownership.params) or given with --tau-empty/--tau-more/--delta, and writes a
new matching_results.tsv plus an unchanged copy of candidate_pairs.tsv. Every match comes from the
scored candidates, so matches stay a subset of candidate_pairs.tsv.
"""
import argparse
import json
import shutil
from pathlib import Path

from .ownership import DISABLED, decide


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predict-dir", required=True, type=Path)
    parser.add_argument("--params-from", type=Path, help="Training run folder with ownership params in metrics.json")
    parser.add_argument("--tau-empty", type=float)
    parser.add_argument("--tau-more", type=float)
    parser.add_argument("--delta", type=float)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    params = dict(DISABLED)
    if args.params_from:
        tuned = json.loads((args.params_from / "metrics.json").read_text()).get("ownership")
        if not tuned:
            parser.error("That training run has no ownership parameters (run medium with this code version)")
        params.update(tuned["params"])
    for name in ("tau_empty", "tau_more", "delta"):
        if getattr(args, name) is not None:
            params[name] = getattr(args, name)
    model = json.loads((args.predict_dir / "model_used.json").read_text())
    print(f"Thresholds {model['threshold']} / {model.get('threshold_extra')}; ownership params {params}", flush=True)

    scored = {}
    with (args.predict_dir / "all_scores.tsv").open() as f:
        next(f)
        for line in f:
            anchor, target, p = line.rstrip("\n").split("\t")
            scored.setdefault(anchor, []).append((target, float(p)))
    decided = decide(scored, model["threshold"], model.get("threshold_extra"), params)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    before = after = added = removed = 0
    old_matches = {}
    with (args.predict_dir / "matching_results.tsv").open() as f:
        next(f)
        for line in f:
            anchor, _, ids = line.rstrip("\n").partition("\t")
            old_matches[anchor] = set(filter(None, ids.split(",")))
    partial = args.output_dir / "matching_results.tsv.partial"
    with (args.predict_dir / "candidate_pairs.tsv").open() as cands, partial.open("x") as out:
        next(cands)
        out.write("source1_entity_id\tmatched_entity_ids\n")
        for line in cands:
            anchor, _, ids = line.rstrip("\n").partition("\t")
            allowed = set(filter(None, ids.split(",")))
            matches = decided.get(anchor, set())
            if not matches <= allowed:
                raise ValueError(f"{anchor}: a match is not among its candidates")
            old = old_matches.get(anchor, set())
            before += len(old)
            after += len(matches)
            added += len(matches - old)
            removed += len(old - matches)
            out.write(f"{anchor}\t{','.join(sorted(matches))}\n")
    partial.rename(args.output_dir / "matching_results.tsv")
    shutil.copy2(args.predict_dir / "candidate_pairs.tsv", args.output_dir / "candidate_pairs.tsv")
    print(f"Matches: {before:,} -> {after:,} (added {added:,}, removed {removed:,})")
    print(f"Wrote {args.output_dir / 'matching_results.tsv'}; validate it before uploading.")


if __name__ == "__main__":
    main()
