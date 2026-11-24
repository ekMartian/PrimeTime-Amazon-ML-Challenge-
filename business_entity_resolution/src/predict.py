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
from . import stage2
from .submission.build_submission import output_writers, write_row

BATCH = 256          # anchors scored together: one model call per batch instead of per anchor
SCORE_FLOOR = 0.02   # scored pairs at or above this are saved to all_scores.tsv for re-decision


def predict_shard(model_path, index_path, source1, output_dir, shard, shards):
    """Predict every `shards`-th test anchor starting at `shard`, writing complete TSVs plus
    claims.tsv (anchor, record, probability) for the global assignment step."""
    model = json.loads(Path(model_path).read_text())
    scorer = Scorer(model)
    index = CandidateIndex(index_path)
    done = 0
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    s2_out = (Path(output_dir) / "stage2.tsv").open("x") if "stage2" in model else None
    try:
        with output_writers(output_dir) as writers, (Path(output_dir) / "claims.tsv").open("x") as claims, \
                (Path(output_dir) / "scores.tsv").open("x") as saved:
            batch = []

            def flush():
                rows = [f for _, _, pairs in batch for _, f in pairs]
                probabilities = iter(scorer.score(rows))
                for row, candidates, pairs in batch:
                    scored = [(target, next(probabilities)) for target, _ in pairs]
                    picked = select(scored, model["threshold"], model.get("threshold_extra"))
                    probs = dict(scored)
                    claims.writelines(f"{row['entity_id']}\t{t}\t{probs[t]!r}\n" for t in sorted(picked))
                    saved.writelines(f"{row['entity_id']}\t{t}\t{p:.5f}\n" for t, p in scored if p >= SCORE_FLOOR)
                    if s2_out:
                        # Stage-2 inputs that need only this business; rival features come at merge.
                        rows = {t["entity_id"]: t for t in candidates}
                        local = stage2.local_features([(t, float(f"{p:.5f}")) for t, p in scored], rows,
                                                      dict(pairs), len(candidates))
                        s2_out.writelines(f"{row['entity_id']}\t{row['country']}\t{t}\t{p:.5f}\t"
                                          + ",".join(f"{x:.5g}" for x in f) + "\n" for t, p, f in local)
                    write_row(writers, row["entity_id"], [t["entity_id"] for t in candidates],
                              [t["entity_id"] for t in candidates if t["entity_id"] in picked])
                batch.clear()

            for i, raw in enumerate(records(source1)):
                if i % shards != shard:
                    continue
                row = prepare(raw)
                candidates = index.candidates(row, model["max_candidates"], model["max_postings"])
                batch.append((row, candidates, candidate_features(row, candidates, index.idf())))
                done += 1
                if len(batch) >= BATCH:
                    flush()
                if done % 10000 == 0:
                    label = f"worker {shard + 1}/{shards}: " if shards > 1 else ""
                    print(f"{label}Predicted {done:,} anchors", flush=True)
            flush()
    finally:
        index.close()
        if s2_out:
            s2_out.close()
    return done


def _shard_job(job):
    return predict_shard(*job)


def owners(shard_dirs):
    """Each S2/S3 record belongs to at most one S1 business (true in the training labels):
    the most probable claimant keeps it."""
    best = {}
    for shard_dir in shard_dirs:
        with (shard_dir / "claims.tsv").open() as f:
            for line in f:
                anchor, target, p = line.rstrip("\n").split("\t")
                key = (float(p), anchor)
                if target not in best or key > best[target]:
                    best[target] = key
    return {target: anchor for target, (_, anchor) in best.items()}


def merge(shard_dirs, output_dir, assignment=True):
    """Concatenate shard outputs (headers once) with the same partial-then-rename safety,
    dropping matches that another S1 business claims with a higher probability."""
    output_dir.mkdir(parents=True, exist_ok=True)
    owner = owners(shard_dirs) if assignment else None
    removed = 0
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
                    if owner is None or name != "matching_results.tsv":
                        shutil.copyfileobj(part, out)
                        continue
                    for line in part:
                        anchor, _, ids = line.rstrip("\n").partition("\t")
                        kept = [t for t in ids.split(",") if t and owner.get(t) == anchor]
                        removed += len([t for t in ids.split(",") if t]) - len(kept)
                        out.write(f"{anchor}\t{','.join(kept)}\n")
        partial.rename(final)
    return removed


def stage2_merge(shard_dirs, output_dir, model, threads):
    """Stage-2 decisions for every test business, for each stage-2 variant in the model: add
    the rival features (best other S1 claimant of each record, from all saved scores), re-score,
    select with the business's country thresholds, keep each record for its most probable
    claimant, and write complete TSVs to output_dir/<variant>/ and output_dir/<variant>_global/
    (global thresholds everywhere). Training reports the audit score of each."""
    claims = stage2.Claims()
    for shard_dir in shard_dirs:
        with (shard_dir / "scores.tsv").open() as f:
            for line in f:
                anchor, target, p = line.rstrip("\n").split("\t")
                claims.add(anchor, target, float(p))
    stage1 = 0
    with (output_dir / "matching_results.tsv").open() as f:
        next(f)
        for line in f:
            stage1 += len([t for t in line.rstrip("\n").partition("\t")[2].split(",") if t])
    counts = {"stage1": stage1}
    for variant in stage2.VARIANTS:
        if variant not in model:
            continue
        s2 = model[variant]
        scorer = stage2.Scorer(s2["model"], s2.get("drop", ()))
        country_of, scored = {}, {}

        def rescore(group):
            q = scorer.score([stage2.full_features(a, t, p, f, claims) for a, t, p, f in group], threads)
            for (a, t, _, _), value in zip(group, q):
                scored.setdefault(a, []).append((t, value))

        for shard_dir in shard_dirs:
            group, last = [], None
            with (shard_dir / "stage2.tsv").open() as f:
                for line in f:
                    anchor, country, target, p, feats = line.rstrip("\n").split("\t")
                    if anchor != last and len(group) >= 50000:
                        rescore(group)
                        group = []
                    last = anchor
                    country_of[anchor] = country
                    group.append((anchor, target, float(p), [float(x) for x in feats.split(",")]))
            if group:
                rescore(group)
        for name, thresholds in ((variant, s2), (variant + "_global", {**s2, "by_country": {}})):
            chosen = stage2.decide(scored, country_of, thresholds)
            out_dir = output_dir / name
            out_dir.mkdir(exist_ok=False)
            matches = 0
            partial = out_dir / "matching_results.tsv.partial"
            with (output_dir / "candidate_pairs.tsv").open() as cands, partial.open("x") as out:
                next(cands)
                out.write("source1_entity_id\tmatched_entity_ids\n")
                for line in cands:
                    anchor, _, ids = line.rstrip("\n").partition("\t")
                    kept = chosen.get(anchor, set())
                    if not kept <= set(filter(None, ids.split(","))):
                        raise ValueError(f"{anchor}: a stage-2 match is not among its candidates")
                    matches += len(kept)
                    out.write(f"{anchor}\t{','.join(sorted(kept))}\n")
            partial.rename(out_dir / "matching_results.tsv")
            shutil.copy2(output_dir / "candidate_pairs.tsv", out_dir / "candidate_pairs.tsv")
            counts[name] = matches
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reuse-index", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel processes sharing the read-only index (CPU cores to use)")
    parser.add_argument("--no-assignment", action="store_true",
                        help="Keep matches claimed by several S1 businesses (disable global assignment)")
    parser.add_argument("--keep-shards", action="store_true", help="Keep per-worker files (debugging)")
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
    shard_root = args.output_dir / "shards"
    shard_dirs = [shard_root / f"shard{k}" for k in range(args.workers)]
    jobs = [(args.model, args.index, source1, shard_dirs[k], k, args.workers) for k in range(args.workers)]
    if args.workers == 1:
        counts = [predict_shard(*jobs[0])]
    else:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            counts = pool.map(_shard_job, jobs)
    print(f"Predicted {sum(counts):,} anchors with {args.workers} worker(s); merging", flush=True)
    removed = merge(shard_dirs, args.output_dir, assignment=not args.no_assignment)
    # Keep every scored pair (p >= SCORE_FLOOR) so decision rules can be re-applied later
    # without re-running prediction (src.reassign).
    with (args.output_dir / "all_scores.tsv").open("w") as out:
        out.write("source1_entity_id\tcandidate_entity_id\tprobability\n")
        for shard_dir in shard_dirs:
            with (shard_dir / "scores.tsv").open() as part:
                shutil.copyfileobj(part, out)
    (args.output_dir / "model_used.json").write_text(args.model.read_text())
    if "stage2" in model:
        counts = stage2_merge(shard_dirs, args.output_dir, model, args.workers)
        print("Stage 2 versions written next to the stage-1 files; matches per version: "
              + ", ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)
    if not args.no_assignment:
        print(f"Global assignment removed {removed:,} matches claimed with higher probability elsewhere", flush=True)
    if not args.keep_shards:
        shutil.rmtree(shard_root)


if __name__ == "__main__":
    main()
