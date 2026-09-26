"""Generate complete test outputs with a separate test-only retrieval index."""
import argparse
import json
import multiprocessing
import shutil
from pathlib import Path

from .blocking.candidate_generation import CandidateIndex
from .blocking.normalize import prepare
from .config import records
from .features import FEATURE_NAMES, candidate_features
from .model import Scorer, select
from .submission.build_submission import output_writers, write_row

BATCH = 256   # anchors scored together: one model call per batch instead of per anchor


def predict_shard(model_path, index_path, source1, output_dir, shard, shards):
    """Predict every `shards`-th test anchor starting at `shard`, writing complete TSVs."""
    model = json.loads(Path(model_path).read_text())
    scorer = Scorer(model)
    index = CandidateIndex(index_path)
    done = 0
    try:
        with output_writers(output_dir) as writers:
            batch = []

            def flush():
                rows = [f for _, _, pairs in batch for _, f in pairs]
                probabilities = iter(scorer.score(rows))
                for row, candidates, pairs in batch:
                    scored = [(target, next(probabilities)) for target, _ in pairs]
                    picked = select(scored, model["threshold"], model.get("threshold_extra"))
                    write_row(writers, row["entity_id"], [t["entity_id"] for t in candidates],
                              [t["entity_id"] for t in candidates if t["entity_id"] in picked])
                batch.clear()

            for i, raw in enumerate(records(source1)):
                if i % shards != shard:
                    continue
                row = prepare(raw)
                candidates = index.candidates(row, model["max_candidates"], model["max_postings"])
                batch.append((row, candidates, candidate_features(row, candidates)))
                done += 1
                if len(batch) >= BATCH:
                    flush()
                if done % 10000 == 0:
                    label = f"worker {shard + 1}/{shards}: " if shards > 1 else ""
                    print(f"{label}Predicted {done:,} anchors", flush=True)
            flush()
    finally:
        index.close()
    return done


def _shard_job(job):
    return predict_shard(*job)


def merge(shard_dirs, output_dir):
    """Concatenate shard outputs (headers once) with the same partial-then-rename safety."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("matching_results.tsv", "candidate_pairs.tsv"):
        final = output_dir / name
        if final.exists():
            raise FileExistsError("Output already exists; choose a fresh output directory")
        partial = final.with_suffix(".tsv.partial")
        with partial.open("x", encoding="utf-8") as out:
            for k, shard_dir in enumerate(shard_dirs):
                with (shard_dir / name).open(encoding="utf-8") as part:
                    header = part.readline()
                    if k == 0:
                        out.write(header)
                    shutil.copyfileobj(part, out)
        partial.rename(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reuse-index", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel processes sharing the read-only index (CPU cores to use)")
    parser.add_argument("--allow-smoke-model", action="store_true",
                        help="Explicitly allow a model trained using a reduced target pool")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    model = json.loads(args.model.read_text())
    if model["version"] not in (1, 2) or model["features"] != FEATURE_NAMES:
        raise ValueError("Model feature schema is incompatible; retrain with this code version")
    if model["training_scope"] == "SMOKE_ONLY_REDUCED_TARGET_POOL" and not args.allow_smoke_model:
        parser.error("Smoke model: retrain against the full target pool or explicitly use --allow-smoke-model")
    Scorer(model)   # fail now, not inside a worker, if e.g. LightGBM is missing
    test = args.data_dir / "test"
    paths = [test / f"test_source{s}.tsv" for s in (2, 3)]
    if args.reuse_index:
        if not args.index.is_file():
            parser.error("No index to reuse")
        index = CandidateIndex(args.index)
        index.validate_sources(paths)
    else:
        index = CandidateIndex.build(args.index, paths, workers=args.workers)
    index.close()
    source1 = test / "test_source1.tsv"
    if args.workers == 1:
        predict_shard(args.model, args.index, source1, args.output_dir, 0, 1)
        return
    shard_root = args.output_dir / "shards"
    shard_dirs = [shard_root / f"shard{k}" for k in range(args.workers)]
    jobs = [(args.model, args.index, source1, shard_dirs[k], k, args.workers) for k in range(args.workers)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        counts = pool.map(_shard_job, jobs)
    print(f"Predicted {sum(counts):,} anchors with {args.workers} workers; merging", flush=True)
    merge(shard_dirs, args.output_dir)
    shutil.rmtree(shard_root)


if __name__ == "__main__":
    main()
