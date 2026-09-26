"""Paired comparison of two training runs on the same businesses.

    python3 -m src.compare_runs artifacts/medium-OLD artifacts/medium-NEW [--set audit]

Both runs must use the same seed and sample (same MEDIUM_ANCHORS/POOL), so they score the same
S1 businesses. Reports the mean score of each, the per-business wins/losses, and a 95% paired
bootstrap interval for the difference (NEW - OLD). Only trust a change whose interval is above 0.
"""
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--set", default="audit",
                        help="audit (honest held-out, default), audit_assigned, audit_base_rivals, audit_ownership, dev_oof")
    parser.add_argument("--new-set", default=None,
                        help="Set to read from NEW (default: same as --set). With OLD = NEW this compares two "
                             "decision rules inside one run, e.g. --set audit_base_rivals --new-set audit_ownership")
    parser.add_argument("--resamples", type=int, default=5000)
    args = parser.parse_args()
    old = json.loads((args.old / "anchor_scores.json").read_text())[args.set]
    new = json.loads((args.new / "anchor_scores.json").read_text())[args.new_set or args.set]
    if set(old) != set(new):
        raise SystemExit(f"The runs scored different businesses ({len(set(old) ^ set(new))} differ): "
                         "use the same SEED, MEDIUM_ANCHORS and POOL for both.")
    ids = sorted(old)
    diffs = [new[i] - old[i] for i in ids]
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(0)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(args.resamples))
    low, high = boots[int(0.025 * args.resamples)], boots[int(0.975 * args.resamples) - 1]
    better = sum(d > 1e-12 for d in diffs)
    worse = sum(d < -1e-12 for d in diffs)
    print(f"Set: {args.set} -> {args.new_set or args.set} ({n:,} businesses)")
    print(f"  old {args.old.name}: {sum(old.values()) / n:.4f}")
    print(f"  new {args.new.name}: {sum(new.values()) / n:.4f}")
    print(f"  difference: {mean:+.4f}   95% interval [{low:+.4f}, {high:+.4f}]")
    print(f"  businesses better: {better}, worse: {worse}, unchanged: {n - better - worse}")
    if low > 0:
        verdict = "NEW IS BETTER (the interval is above zero)"
    elif high < 0:
        verdict = "NEW IS WORSE (the interval is below zero)"
    else:
        verdict = "NO CLEAR DIFFERENCE (the interval includes zero)"
    print(f"  verdict: {verdict}")


if __name__ == "__main__":
    main()
