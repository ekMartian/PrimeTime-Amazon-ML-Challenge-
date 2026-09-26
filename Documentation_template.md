# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** PrimeTime
**Team Members:** [Fill in team members before submission]
**Submission Date:** [Fill in actual submission date]
**Status:** Implemented baseline; full-data training and test submission pending.

---

## 1. Executive Summary
We use disk-backed lexical blocking followed by a logistic pair classifier trained
from scratch on the provided labels. An entity-grouped validation split selects a
threshold using singleton-aware macro F0.5. The implementation produces both the
actual scored candidate set and the final predicted matches.

---

## 2. Methodology

### 2.1 Problem Analysis
The supplied files contain 2,206,821 training reference records, 10,320,219 training
target records, 1,732,544 test reference records, and 9,969,589 test target records.
The statement describes legal-suffix, spelling, address, and transliteration noise;
spot inspection also shows names in Indian scripts. These observations are not a
complete EDA. The country vocabulary must remain open because France is test-only.

### 2.2 Solution Strategy
Normalize fields, retrieve candidates from country-aware lexical keys, rank and cap
the union, compute pair features, and classify each candidate independently. Leave
the result empty when no candidate clears the tuned threshold. No external business
lookup, geocoding, pretrained model, or data augmentation is used.

**Approach Type:** Blocking + classifier.
**Core Contribution:** Reproducible baseline with disk-backed retrieval and exact
candidate-output accounting. No claim of a novel model architecture.

---

## 3. Candidate Generation (Blocking)
Each S2/S3 record is stored in SQLite with a bounded set of lexical postings.
Candidate queries union all eligible key hits, suppress keys with more than 200
postings, then keep up to 60 records ranked by twice name-token Jaccard plus
address-token Jaccard. The final capped list is exactly the set scored by the model.

- **Blocking keys used:** Normalized country combined with sorted full core name,
  sorted consonant-skeleton name (spelling variants such as Krishna/Krisna agree),
  up to six longest name tokens, four-character token prefixes/suffixes,
  name-prefix/address-number combinations (up to three numeric address tokens), and
  pairs of the four longest skeleton name tokens (selective even when single common
  words exceed the posting cap). Keys are stored as 64-bit hashes to keep the index
  small. Name-free address keys (longest address numbers × longest distinctive address
  words) retrieve matches whose names differ or are in another script, and a no-space
  name key matches website-style names ("UROLOGYREGIONALGROUP.COM").
  Normalization transliterates Indian scripts (Devanagari table; Bengali, Gurmukhi,
  Gujarati, Oriya, Tamil, Telugu, Kannada and Malayalam via their parallel Unicode layout)
  into Latin, strips accents on Latin letters, "M/s", titles, web suffixes and legal forms
  (including French and transliterated Hindi ones), unifies Shree/Shri/Sri, joins initials
  (M.G. → mg), strips leading zeros from numbers, and maps state codes/native-script state
  names, renamed cities and country spellings to one form.
- **Candidate pairs generated:** Full test total not measured yet.
- **Recall monitoring:** Held-out candidate recall and oracle macro F0.5 are reported.
  Recall is not guaranteed. Common-key suppression, candidate caps, inconsistent
  country labels, empty names, and transliteration can all cause misses.

---

## 4. Matching Model

**Features used:**
- Name features: exact raw-normalized/core-normalized agreement, token Jaccard,
  SequenceMatcher ratio, and character-trigram Jaccard.
- Address features: exact normalized agreement, token Jaccard, SequenceMatcher
  ratio, numeric-token overlap, and numeric conflict.
- Other: missing-name/address indicators, name/address overlap interaction, and
  consonant-skeleton name Jaccard.
- Numbers: dropped-digit relation (typo), near-miss relation (neighbouring business),
  swapped digits; names: extra-word counts in each direction, no-space equality/containment,
  skeleton trigram similarity; state match/conflict; candidate source (S2/S3).
- Candidate-context: retrieval score, whether the candidate has the anchor's best
  retrieval score, and its gap to that best score.

**Model type:** LightGBM gradient-boosted trees (MIT; 400 trees, 63 leaves, learning rate 0.05,
fixed settings) over 27 features; fallback logistic regression, 27 features plus bias, implemented in Python's
standard library; deterministic shuffled SGD with L2 regularization of weights.
New code and generated weights use MIT; no pretrained model is used.
**Threshold selection method:** Sample S1 entities using seeded reservoir sampling;
split anchors 80/20; train on retrieved labeled pairs from the 80%; maximize exact
macro F0.5 on the 20% over two thresholds: one for the anchor's most likely candidate
and one for additional matches (0.05 grid, refined in 0.01 steps). Ties favor higher
thresholds. Refit on all sampled anchors for export. A second untouched holdout is
still needed for an unbiased final estimate; refitting may change calibration.

---

## 5. Results & Error Analysis

- **Full-target-pool validation F0.5:** Not measured yet.
- **Functionality check only (2026-09-25):** 200 randomly sampled training anchors;
  their 693 true targets plus 4,000 distractors; 160 training and 40 validation
  anchors; 15 training epochs; seed 2026. Threshold 0.35, holdout macro F0.5
  0.942141, candidate recall 0.883562, and candidate-oracle macro F0.5 0.942141.
  This deliberately reduced, label-informed target universe is much easier than
  the actual task. These numbers are not competition-quality validation results.
- **False positives/negatives:** The training command writes up to 100 error cases
  to `validation_errors.json`. Full-pool error patterns have not been established.
- **Implementation verification:** Five tests passed, including an end-to-end CLI
  fixture with France only in test and official validation with target-ID checking.

---

## 6. Conclusion
The baseline provides a complete development path from records to both required TSV
formats. Small-scale tests establish that the pipeline runs and honors the output
contract; they do not establish leaderboard quality or full-scale throughput.
Next work is full-pool blocking evaluation, classifier improvement, country-transfer
validation, independent holdout evaluation, and final test generation.

---

## Appendix

### A. Code Artefacts
All pipeline source is under `code/business_entity_resolution/src/`. From the
pipeline directory run `python3 -m src.train`, then `python3 -m src.predict`, then
`python3 -m src.submission.validate_submission`. The pipeline README contains exact
arguments, smoke/full-run distinctions, resource considerations, and packaging
instructions. Tested with Python 3.12.0; no third-party dependencies. The generated
model stores feature order, weights, threshold, and retrieval settings as JSON.

### B. Additional Results
No public/private leaderboard result or full test outputs have been generated by
this implementation yet. Replace the pending items with measured full-run results
before submitting this document.

---

**Note:** Teams can modify sections according to their approach while maintaining clarity and technical depth.
