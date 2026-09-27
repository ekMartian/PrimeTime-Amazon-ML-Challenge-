# Reproduce the PrimeTime baseline

For managed cloud training, see the complete [SageMaker setup and run guide](cloud/README.md).
It includes AWS authentication, IAM policies, S3 upload, small/full-target runs,
monitoring, artifact download, and offline prediction commands.

Run the commands below **from this directory**. Tested on Python 3.12.0.
`requirements.txt` has no third-party dependencies. No network, API keys, downloaded
models, or external data are required. Supply the original challenge dataset with
`train/train_source{1,2,3}.tsv`, `train/train_ground_truth.tsv`, and
`test/test_source{1,2,3}.tsv` under your data directory.

## Reproduce the final submission (end to end)

Data layout: a dataset folder containing `train/train_source{1,2,3}.tsv`, `train/train_ground_truth.tsv`
and `test/test_source{1,2,3}.tsv`. From this folder (`code/business_entity_resolution/`):

```
pip install -r requirements.txt
python3 -m unittest tests.test_pipeline          # 13 tests
DATA=/path/to/dataset WORKERS=10 MAX_RAM_GB=15 CANDIDATES=80 OUTPUT_FROM=auto bash safe_run.sh submit
```

`submit` runs, in order: full training (normalization and index of all training S2/S3 records, 20,000
sampled training businesses, stage-1 LightGBM with 5-fold out-of-fold thresholds, rival scoring, stage-2
context re-scorer, audit evaluation), then prediction for every test S1 business (test index, candidate
generation = blocking, scoring, global assignment, stage-2 versions), the official validator on every
version, and finally copies the chosen version's `matching_results.tsv` and `candidate_pairs.tsv` to the
repository's `output/` folder. `candidate_pairs.tsv` is exactly the candidate list each business's
models scored. With `OUTPUT_FROM=auto` the stage-2 version is used when its audit score beats stage 1 by
at least 0.002 (in our final run: stage 1 0.9607, stage 2 0.9666, stage 2 chosen). Runtime on a 12-core
laptop: about 5 hours; about 45 GB of free disk is needed for the temporary indexes.

The same steps without the wrapper:

```
python3 -m src.train --data-dir DATA --work-dir runs/full --max-anchors 20000 --max-candidates 80 \
    --model lgbm --workers 10 --competition 1 --stage2 1
python3 -m src.predict --data-dir DATA --model runs/full/model.json --index runs/test.sqlite \
    --output-dir runs/predict --workers 10
# final files: runs/predict/stage2/matching_results.tsv and runs/predict/stage2/candidate_pairs.tsv
```

## 1. Verify the implementation

```bash
python3 -m unittest discover -s tests -v
```

The tests check singleton/macro scoring, preservation of Indian scripts, unseen
country retrieval, candidate containment, and a full train/predict/official-validator
cycle with a synthetic fixture whose test country is France.

## 2. Bounded smoke run on the supplied data

```bash
python3 -m src.train \
  --data-dir /Users/ashwath/Desktop/student_resource/dataset \
  --work-dir artifacts/smoke \
  --max-anchors 200 --negative-limit 4000 --epochs 15
```

Replace the data path as needed. The trainer samples anchors uniformly using a
seeded streaming reservoir. It scans the source files even in smoke mode, retaining
the sampled anchors' labeled targets plus a bounded number of distractors. This
label-informed reduction is for **smoke testing only**: it makes retrieval much
easier, and its metrics must not be reported as full-data performance. The first
4,000 non-positive target rows are used as distractors, not a representative sample.

## 3. Train with the complete target universe

```bash
python3 -m src.train \
  --data-dir /Users/ashwath/Desktop/student_resource/dataset \
  --work-dir artifacts/full \
  --max-anchors 5000 --max-candidates 60 --max-postings 200 --epochs 20
```

Omitting `--negative-limit` indexes **all training S2/S3 records**. The classifier
uses all retrieved pairs for the sampled S1 anchors. Increase `--max-anchors` for
more training coverage after profiling memory and runtime. The 80/20 holdout splits
complete anchors, then searches two thresholds (one for each anchor's most likely
candidate, one for any additional matches) on a 0.05 grid refined to 0.01. It does
not split pairs randomly. Retrieval misses count as false negatives during scoring.

The work directory contains `train.sqlite`, `model.json`, `metrics.json`, and up to
100 held-out error examples in `validation_errors.json`. Metrics include blocking
recall, the oracle macro score possible given those candidates, threshold-tuning
score, and scores by country. The exported model is refitted on all sampled anchors;
reported validation scores belong to the pre-refit model.

Choose a **fresh work directory** for each experiment: existing indexes are not
overwritten. An interrupted index is incomplete and must not be reused. There is
no training-resume implementation. The full target index can be large: each target
contributes multiple postings. Provision ample disk and benchmark before scaling.

## 4. Generate all test outputs

```bash
python3 -m src.predict \
  --data-dir /Users/ashwath/Desktop/student_resource/dataset \
  --model artifacts/full/model.json \
  --index artifacts/test.sqlite \
  --output-dir ../../output
```

Test targets are indexed independently of training targets. Every test S1 row is
processed, with no country whitelist. The saved model carries retrieval settings
so inference uses the same caps. The candidate TSV contains exactly the post-ranking
set passed to the classifier; no extra candidates are introduced after scoring.

Use `--reuse-index` to reuse a completed test index with the same input paths, sizes,
and modification times. Output files must not already exist. Interrupted predictions
leave `.partial` files; use a fresh output directory to restart. No final-named TSVs
are published until inference finishes. Smoke models are rejected by default;
`--allow-smoke-model` exists only for deliberate pipeline checks.

## 5. Validate and package

```bash
python3 -m src.submission.validate_submission \
  --matching ../../output/matching_results.tsv \
  --candidate ../../output/candidate_pairs.tsv \
  --test-dir /Users/ashwath/Desktop/student_resource/dataset/test \
  --check-ids
```

This is the supplied official validator, copied locally so this folder is
self-contained. `--check-ids` also verifies target existence; the official script
can require several GB of RAM on the full outputs. Without it, existence checking
is skipped. The writer itself enforces matches ⊆ candidates. Validation verifies
format, not accuracy.

Upload only `matching_results.tsv` to the leaderboard. The final ZIP must contain
`output/` with both TSVs, this pipeline under `code/business_entity_resolution/`,
and the completed root `Documentation_template.md`. Include the chosen model,
metrics, and exact experiment settings for auditability; exclude disposable SQLite
indexes, caches, and supplied raw data. Fill team members and actual full-run results
before packaging. No final submission ZIP has been created yet.

## Source layout

- `src/config.py`: streaming input and defaults.
- `src/blocking/`: normalization, blocking keys, disk-backed candidate index.
- `src/features.py`, `src/model.py`: pair features and logistic regression.
- `src/train.py`: sampling, grouped holdout, threshold selection, model serialization.
- `src/predict.py`: streaming test inference.
- `src/evaluate.py`: exact singleton-aware macro F0.5 and CLI evaluation.
- `src/submission/`: dual-output writer and supplied validator.

Standalone evaluation accepts a complete predictions file for the provided truth:

```bash
python3 -m src.evaluate --truth path/to/heldout_truth.tsv --predictions path/to/heldout_predictions.tsv
```

The default classifier is LightGBM gradient-boosted trees (MIT, 400 trees of up to 63 leaves) over
27 pair features; `--model logistic` selects the dependency-free logistic regression (28 learned
parameters). Both are trained only on
challenge labels. New baseline code and generated weights are MIT licensed as
specified in `LICENSE`; the supplied challenge validator retains its original terms.

## Classifier and parallel prediction

Install the optional classifier with `pip install lightgbm` (on some Macs LightGBM also needs
`brew install libomp`, or use `conda install -c conda-forge lightgbm`). `src.train --model auto`
(the default) uses LightGBM when it is importable and logistic regression otherwise; the choice is
recorded in `metrics.json` and `model.json`.

`src.predict --workers N` builds the test index once, then scores every N-th anchor in each of N
processes that share the read-only index, and merges the shards. Output rows are identical to a
single-worker run (row order differs, which the format allows).

`validation_errors.json` lists up to 200 held-out errors. Each miss is split into
`missed_not_retrieved` (blocking never proposed it) and `missed_rejected` (proposed, but scored
below threshold, with its probability); `metrics.json` totals both under `missed_matches`.

## Evaluation protocol, global assignment and experiments

Training shuffles the sampled S1 businesses (seed `--seed`) and sets aside 20% as an **audit** set
that no decision ever sees (its errors are not written out). The other 80% (**dev**) are split into
`--folds` folds; each fold is scored by a model trained on the others, and the two thresholds are
chosen on these out-of-fold predictions. The final model is trained on all dev pairs and scored
once on the audit set. `metrics.json` reports `dev_oof_macro_f0.5` (used for tuning) and
`audit_macro_f0.5` (the honest estimate).

Every S2/S3 record belongs to at most one S1 business in the training labels. Prediction keeps a
record claimed by several S1 businesses only for the most probable one (`--no-assignment` turns
this off). Training measures the same step: `audit_macro_f0.5_assigned` also scores rival S1
businesses from the whole S1 file that would claim the audit set's predicted records
(`--competition 0` skips this).

Addresses are parsed into house number, unit, postcode, street words, locality and state (codes
only where a state belongs, e.g. "Miami FL 33101"), each compared by its own features.

Experiments: `anchor_scores.json` holds per-business scores. Compare two runs on the same seed and
sample with `python3 -m src.compare_runs OLD_RUN NEW_RUN` (paired bootstrap interval). Switch
feature groups off with `--exclude-features components,names_min,context` for ablations.

## Stage 2: context re-scorer (`src/stage2.py`)

After the pair model, a second small LightGBM re-scores every pair with stage-1 probability
>= 0.02 using context the pair model cannot see: the pair's rank and gap within its business, how
many strong candidates the business has, **twins** (similarity to the business's other confident
records, e.g. the S3 copy of a matching S2 record), and **rivals** (the best probability any other
S1 business gives the same record). It starts from the stage-1 log-odds and only learns
regularised corrections, with monotone constraints (a stronger rival never raises a score).

It is trained on out-of-fold stage-1 probabilities, its thresholds are cross-fitted on dev (per
country only where that clearly helps; unseen countries use global thresholds) and it is scored
once on audit. Two variants are trained: `stage2` and `stage2_norival` (without rival features).
`metrics.json -> stage2` and the `STAGE2`/`STAGE2_NORIVAL` summary lines report each; paired
comparison: `python3 -m src.compare_runs RUN RUN --set audit_assigned --new-set audit_stage2`.

Prediction writes the stage-1 files as before, plus complete, validated versions in
`output/stage2/`, `output/stage2_global/`, `output/stage2_norival/`, `output/stage2_norival_global/`.
`safe_run.sh` settings: `STAGE2=0` disables it; `CANDIDATES=100` keeps more candidates per business;
`OUTPUT_FROM=stage2` (etc.) chooses which version `submit` copies into `output/`.
