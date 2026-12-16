# PrimeTime — Amazon ML Challenge 2026

Build an entity-resolution system: given a business in **Source 1**, find **all**
records in Sources 2 and 3 representing the same real-world business. A matching
name alone is insufficient: two branches or unrelated businesses can share a name.
Use the business name and address together. Some Source 1 businesses have no matches.

This repository now contains a runnable baseline. It is a starting point for model
development, not a claim of competition-ready accuracy or full-scale throughput.

## What you have to do

1. Read the supplied training records and their ground truth. All files are TSV:
   use an explicit tab separator and preserve IDs as strings. Ground truth provides
   a comma-separated set of S2/S3 IDs for each S1 ID; empty means no matches.
2. Normalize noisy business names and addresses. Handle legal suffixes, punctuation,
   spelling changes, abbreviations, missing address parts, and multiple scripts.
   Keep originals available for future feature improvements.
3. Generate a manageable candidate set for every Source 1 entity. Comparing every
   possible pair is impractical: the test set has 1,732,544 reference records and
   9,969,589 target records. Blocking should retain true matches while avoiding most
   unrelated comparisons. A true match excluded here cannot be recovered later.
4. Train a model to classify candidate pairs as matching or nonmatching. Source 1
   is deduplicated, but one S1 can match several S2 records and several S3 records.
   Do not impose a single-best-match rule or force every S1 to have a match.
5. Hold out complete S1 entities for validation. Keeping pairs from the same S1 in
   both train and validation would leak entity-specific information. Tune the
   acceptance threshold against the **per-entity macro F0.5**, not pair accuracy.
6. Predict for every test S1 entity, including **France**, which is absent from
   training. Never restrict the pipeline's country vocabulary to US and India.
7. Produce both output files, run the supplied validator, and package your code,
   outputs, environment instructions, and methodology document.

## How scoring works

For one S1 entity, compare the predicted set of IDs with its true set:

- TP: IDs in both sets; FP: predicted IDs that are wrong; FN: true IDs you missed.
- Precision = TP / (TP + FP); recall = TP / (TP + FN).
- F0.5 = 1.25 × precision × recall / (0.25 × precision + recall).
- Equivalently, F0.5 = 1.25 × TP / (1.25 × TP + FP + 0.25 × FN).
- A true singleton scores **1** if you predict nothing, **0** if you predict any ID.
- An entity with true matches scores **0** if you find none.
- Average these scores over **all S1 entities**, including singletons. Each S1 gets
  equal weight, regardless of its number of matches. Do not use a pooled pair score.

Example: truth `{S2-a, S3-b}`, prediction `{S2-a, S3-b, S3-wrong}` gives precision
2/3, recall 1, and F0.5 ≈ 0.714. The denominator gives an FP four times the penalty
of an FN; this is why cautious matching and singleton handling matter.

## Required deliverables

`output/matching_results.tsv` has exactly these columns:
`source1_entity_id` and `matched_entity_ids`. The second field is a comma-separated
ID list with no spaces between IDs; it is empty for no matches.

`output/candidate_pairs.tsv` has `source1_entity_id` and `candidate_entity_ids`.
This must contain the **actual final candidate set passed to the classifier**,
after any preliminary retrieval/ranking filters. Every final match must be in it.

Both files must have exactly one row for every test S1 ID, no repeated IDs within
a list, and only existing test S2/S3 target IDs. Only `matching_results.tsv` goes
to the leaderboard. Both files go in the final ZIP, together with
`code/business_entity_resolution/` and the filled `Documentation_template.md`.
The private leaderboard determines final ranking; the public score uses only a
subset of the test entities.

Use only the provided data. External business lookups, geocoding services, identity
APIs, and internet data augmentation are prohibited. The final model must be
MIT/Apache-2.0 licensed and no larger than 8B parameters. This baseline learns a
small logistic model from scratch; its new implementation and weights use MIT.

## What has been implemented

- Unicode normalization that preserves Indian-script combining marks.
- SQLite candidate index with country/name/name-number blocking keys, broad-key
  suppression, cheap overlap ranking, and a configurable final candidate cap.
- Name, address, character-trigram, numeric, missingness, and interaction features.
- Logistic regression trained from scratch with reproducible SGD, an S1-grouped
  holdout, macro-F0.5 threshold selection, and refitting on all sampled anchors.
- Streaming inference and both TSV outputs; empty rows are preserved for singletons.
- Official validator, meaningful unit tests, and a complete CLI integration test.

See [run instructions](code/business_entity_resolution/README.md) for exact commands.

## What still needs experimentation

Run training against the full target pool and inspect candidate recall before
trusting any score. The bounded real-data smoke test uses a much easier target pool
and is only a functionality check. Tune blocking keys/caps, study false positives
and false negatives, compare stronger classifiers, and evaluate country transfer
by training on one training country and validating on the other. That transfer
experiment is not implemented automatically by the baseline.

Use a second untouched holdout to measure performance after threshold selection.
The supplied report's holdout score is used to tune the threshold, so it is not an
unbiased final estimate. Model refitting can also shift scores and the best threshold.

Known retrieval limits: country labels must agree after normalization; records with
empty names have no keys; prefixes/suffixes do not solve cross-script transliteration;
common-key suppression and top-k truncation can lose real matches. SQLite bounds
Python memory for retrieval, but tens or hundreds of millions of postings still need
substantial disk space and time. Full-data runtime and final test outputs have not
been verified/generated in this session.
