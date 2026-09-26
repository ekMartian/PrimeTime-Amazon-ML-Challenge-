"""Print a run's held-out errors with the actual names and addresses, for error analysis.

    python3 -m src.show_errors --run artifacts/medium-XXXX --data-dir /path/to/dataset [--limit 60]

Errors are from the dev set (out-of-fold), sorted by score lost. For each anchor: MISSED lines are true matches the model did not predict, marked
[not retrieved] (blocking never proposed them) or [rejected p=0.31] (scored too low);
WRONG lines are predicted non-matches with their probability. A summary follows.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .config import records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="Run folder containing validation_errors.json")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=60, help="How many anchors to print")
    args = parser.parse_args()
    errors = json.loads((args.run / "validation_errors.json").read_text())
    wanted = set()
    for e in errors:
        wanted.add(e["source1_entity_id"])
        wanted.update(e["false_positives"], e["false_negatives"])
    found = {}
    for s in (1, 2, 3):
        for row in records(args.data_dir / "train" / f"train_source{s}.tsv"):
            if row["entity_id"] in wanted:
                found[row["entity_id"]] = row

    def line(tag, id_, note=""):
        r = found.get(id_, {})
        print(f"  {tag:6} {id_:14} {note:18} | {r.get('business_name', '?')} | "
              f"{r.get('business_address', '?')} | {r.get('country', '?')}")

    stats = Counter()
    for e in errors:
        stats["score lost (sum over listed)"] += e.get("score_lost", 0)
        rejected = e.get("missed_rejected", {})
        not_retrieved = e.get("missed_not_retrieved", {})
        stats["missed not retrieved"] += len(not_retrieved)
        if isinstance(not_retrieved, dict):
            for reason in not_retrieved.values():
                stats[f"  not retrieved: {reason or '?'}"] += 1
        stats["missed rejected"] += len(rejected)
        stats["wrong matches"] += len(e["false_positives"])
        country = found.get(e["source1_entity_id"], {}).get("country", "?")
        stats[f"anchors with errors: {country}"] += 1
        for id_ in e["false_negatives"]:
            stats[f"missed from {id_[:2]}"] += 1
    for e in errors[:args.limit]:
        print("=" * 110)
        line("ANCHOR", e["source1_entity_id"], f"[lost {e['score_lost']:.2f}]" if "score_lost" in e else "")
        rejected = e.get("missed_rejected", {})
        why = e.get("missed_not_retrieved", {})
        why = why if isinstance(why, dict) else {}
        for id_ in e["false_negatives"]:
            if id_ in rejected:
                note = f"[rejected p={rejected[id_]:.2f}]"
            else:
                note = {"no shared key": "[NR: no key]", "shared keys too common": "[NR: too common]",
                        "cut by candidate limit": "[NR: cut at cap]"}.get(why.get(id_), "[not retrieved]")
            line("MISSED", id_, note)
        for id_ in e["false_positives"]:
            p = e.get("wrong_probability", {}).get(id_)
            line("WRONG", id_, f"[p={p:.2f}]" if p is not None else "")
    print("=" * 110)
    print(f"Summary over {len(errors)} anchors with errors:")
    for key, value in sorted(stats.items()):
        print(f"  {key:32} {round(value, 2) if isinstance(value, float) else value}")


if __name__ == "__main__":
    main()
