"""Official per-anchor macro F0.5, including singleton semantics."""
import argparse
import json
from .config import truth_rows


def entity_score(expected, predicted):
    expected, predicted = set(expected), set(predicted)
    if not expected:
        return float(not predicted)
    tp = len(expected & predicted)
    return 1.25 * tp / (0.25 * len(expected) + len(predicted))


def macro_score(truth, predictions):
    if not truth:
        raise ValueError("Cannot evaluate an empty ground-truth set")
    return sum(entity_score(expected, predictions.get(id_, set()))
               for id_, expected in truth.items()) / len(truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    truth = dict(truth_rows(args.truth))
    rows = list(truth_rows(args.predictions))
    predictions = dict(rows)
    if len(rows) != len(predictions) or set(predictions) != set(truth):
        raise ValueError("Predictions must contain exactly one row per ground-truth anchor")
    print(json.dumps({"macro_f0.5": macro_score(truth, predictions)}, indent=2))


if __name__ == "__main__":
    main()
