"""Generate complete test outputs with a separate test-only retrieval index."""
import argparse
import json
from pathlib import Path

from .blocking.candidate_generation import CandidateIndex
from .blocking.normalize import prepare
from .config import records
from .features import FEATURE_NAMES, candidate_features
from .model import probability, select
from .submission.build_submission import output_writers, write_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reuse-index", action="store_true")
    parser.add_argument("--allow-smoke-model", action="store_true",
                        help="Explicitly allow a model trained using a reduced target pool")
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    if model["version"] != 1 or model["features"] != FEATURE_NAMES or len(model["weights"]) != len(FEATURE_NAMES) + 1:
        raise ValueError("Model feature schema is incompatible")
    if model["training_scope"] == "SMOKE_ONLY_REDUCED_TARGET_POOL" and not args.allow_smoke_model:
        parser.error("Smoke model: retrain against the full target pool or explicitly use --allow-smoke-model")
    test = args.data_dir / "test"
    paths = [test / f"test_source{s}.tsv" for s in (2, 3)]
    if args.reuse_index:
        if not args.index.is_file():
            parser.error("No index to reuse")
        index = CandidateIndex(args.index)
        index.validate_sources(paths)
    else:
        index = CandidateIndex.build(args.index, paths)
    try:
        with output_writers(args.output_dir) as writers:
            for i, raw in enumerate(records(test / "test_source1.tsv"), 1):
                row = prepare(raw)
                candidates = index.candidates(row, model["max_candidates"], model["max_postings"])
                scored = [(target, probability(model["weights"], features))
                          for target, features in candidate_features(row, candidates)]
                picked = select(scored, model["threshold"], model.get("threshold_extra"))
                matches = [target["entity_id"] for target in candidates if target["entity_id"] in picked]
                write_row(writers, row["entity_id"], [target["entity_id"] for target in candidates], matches)
                if i % 10000 == 0:
                    print(f"Predicted {i:,} anchors", flush=True)
    finally:
        index.close()


if __name__ == "__main__":
    main()
