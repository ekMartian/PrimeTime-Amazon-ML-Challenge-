"""Stream the two exact challenge output formats together."""
import csv
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def output_writers(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    finals = [directory / name for name in ("matching_results.tsv", "candidate_pairs.tsv")]
    if any(path.exists() for path in finals):
        raise FileExistsError("Output already exists; choose a fresh output directory")
    # Interrupted runs leave visibly incomplete .partial files, never final TSVs.
    partials = [path.with_suffix(".tsv.partial") for path in finals]
    with partials[0].open("x", encoding="utf-8", newline="") as matches:
        with partials[1].open("x", encoding="utf-8", newline="") as candidates:
            mw, cw = (csv.writer(f, delimiter="\t", lineterminator="\n") for f in (matches, candidates))
            mw.writerow(["source1_entity_id", "matched_entity_ids"])
            cw.writerow(["source1_entity_id", "candidate_entity_ids"])
            yield mw, cw
    for partial, final in zip(partials, finals):
        partial.rename(final)


def write_row(writers, source_id, candidates, matches):
    candidates, matches = set(candidates), set(matches)
    if not matches <= candidates:
        raise ValueError("Final matches must be a subset of scored candidates")
    mw, cw = writers
    mw.writerow([source_id, ",".join(sorted(matches))])
    cw.writerow([source_id, ",".join(sorted(candidates))])
