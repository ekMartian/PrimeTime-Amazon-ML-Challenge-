# PrimeTime: Business Entity Resolution (Amazon ML Challenge 2026)

Team PrimeTime's entry to the Amazon ML Challenge 2026: given a business in one
reference list, find every record in two other, independent sources that describes
the same real business. The sources share no IDs, the records are noisy and
multilingual, and the test set adds a country (France) that never appears in training.

**Team:** Arnav Kulshreshtha, Ashwath Chandramouli, Rohan Agrawal

**Write-up:** [ekmartian.tech/projects/business-entity-resolution](https://ekmartian.tech/projects/business-entity-resolution)

## Results

| Measure | Score |
|---|---|
| Final submission (macro F0.5) | 0.951 |
| Held-out audit, medium setting (10,000 businesses, 1.5M-record pool) | 0.984 |
| Held-out audit, full pool (20,000 businesses against all 10.3M training records) | 0.967 |

The test run scored all 1,732,544 reference businesses against about 10 million
candidate records and passed the official validator. F0.5 counts a wrong match as
four times worse than a missed one, so the pipeline is built to prefer precision.

## Approach

```
normalise → retrieve candidates → stage 1 pair classifier → stage 2 context re-scorer → thresholds + global assignment
```

- **Normalisation across scripts.** Names and addresses are normalised, and one
  phonetic table, written for Devanagari, is shifted across the Indic Unicode blocks
  to cover nine scripts. A consonant skeleton collapses spelling and transliteration variants.
- **Candidate retrieval without comparing every pair.** A disk-backed SQLite inverted
  index over more than 10 million records, with several key types and a reserved
  candidate budget per route, so no single route crowds out the others.
- **Stage 1.** A LightGBM classifier scores each (business, record) pair on 42
  similarity features.
- **Stage 2.** A second LightGBM re-scores plausible pairs with context stage 1
  cannot see: the pair's rank among the alternatives, twin records, and whether
  another business claims the same record. It trains only on out-of-fold stage-1
  predictions, with monotone constraints.
- **Decisions.** Two acceptance thresholds chosen by cross-validation, then a
  global step so every record belongs to at most one business.
- **Error-driven development.** Tooling pulls real misclassified examples, groups
  the failures, and keeps a fix only if a paired significance test says it helps.

The full methodology, evaluation protocol and error analysis are in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Repository layout

| Path | Contents |
|---|---|
| [`code/business_entity_resolution/`](code/business_entity_resolution/) | The pipeline, tests, and run instructions |
| [`code/business_entity_resolution/cloud/`](code/business_entity_resolution/cloud/) | Optional SageMaker training setup |
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Methodology and results document |
| [`notebooks/`](notebooks/) | Early data exploration scripts |
| [`utils/validate_submission.py`](utils/validate_submission.py) | The challenge's output validator |

## Running it

The challenge dataset is not included. With the data in place:

```bash
cd code/business_entity_resolution
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
DATA=/path/to/dataset bash safe_run.sh submit
```

See [the pipeline README](code/business_entity_resolution/README.md) for every
setting, the smoke run, and how to reproduce the final submission exactly.

## Licence

MIT. See [LICENSE](code/business_entity_resolution/LICENSE).
