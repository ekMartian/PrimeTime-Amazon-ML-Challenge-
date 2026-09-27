# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** PrimeTime
**Team Members:** Arnav Kulshreshtha, Ashwath Chandramouli, [third member]
**Submission Date:** 27 September 2026

---

## 1. Executive Summary
For every Source 1 (S1) business we retrieve candidate S2/S3 records from a disk-backed
inverted index of normalized, transliterated names and parsed addresses, score each pair with
a LightGBM classifier on 42 hand-built similarity features, and then re-score plausible pairs
with a second-stage LightGBM that sees context the pair model cannot: the pair's rank within
its business, twin records, and the best competing S1 claimant of the record. Each S2/S3
record is kept for at most one S1 business (global assignment). Everything is trained from
scratch on the provided labels; no pretrained model or external data is used.

---

## 2. Methodology

### 2.1 Problem Analysis
The data has 2,206,821 training S1 records, 10,320,219 training S2/S3 records, 1,732,544 test
S1 records and 9,969,589 test S2/S3 records. Error review on held-out businesses showed the main
difficulties: names written in Indian scripts (Devanagari, Tamil, Telugu, Kannada, Malayalam,
Bengali, Gujarati, Oriya), digit-for-letter typos (Whiteh0use, 8lack, DI6ITAL), injected noise
words (Center, Services, Pvt), reordered names, abbreviated or reformatted addresses, and
lookalike businesses at the same address (Blue Technology vs Blue Food). In the training
labels every S2/S3 record belongs to at most one S1 business (about 74% belong to one).
France appears only in the test set, so no feature or threshold depends on country identity
for unseen countries.

### 2.2 Solution Strategy
Normalize → block (retrieve candidates) → pair classifier (stage 1) → context re-scorer
(stage 2) → per-business selection with two thresholds → global assignment.

**Approach Type:** Blocking + gradient-boosted classifier + stacked context re-scorer.
**Core Contribution:** Transliteration-aware normalization and blocking, name-word rarity
features, and a second stage that uses cross-business (rival) and within-business (rank,
twin) context, all measured with a leak-free dev/audit protocol.

---

## 3. Candidate Generation (Blocking)
Normalization: Unicode NFKC; rule-based phonetic transliteration of nine Indian scripts
(Devanagari table, other scripts via the shared Unicode layout, with fixes for Tamil ஃ → f,
Malayalam ന്റ → nt, spoken final vowels in southern scripts); casefolding and accent removal;
legal forms removed in English, French and ten transliterated Indian forms ("Private
Limited"); digit-for-letter repair; consonant skeleton and a coarser sound code so spelling
and transliteration variants agree (krishna/krisna, consulting/kanasalatin); addresses parsed
into state, postcode, house number, units, street and locality.

- **Blocking keys used:** full name, skeleton and coarse name, name without spaces
  (website-style names), name tokens, prefixes/suffixes, token pairs, name word × address
  number, address numbers × address words, number × state, and compound keys (name skeleton ×
  house number / locality / state). Keys are 64-bit hashes in SQLite; keys shared by more than
  200 records are skipped.
- **Candidate limit:** 80 per business, ranked by 2 × name overlap + address overlap, with
  one sixth of the slots reserved for the best name-only and one sixth for the best
  address-only candidates, so neither kind of evidence crowds out the other.
- **Candidate recall (held-out, medium setting):** 0.981; the best F0.5 achievable from these
  candidates (oracle) is 0.994.

---

## 4. Matching Model

**Stage 1 features (42 used):**
- Name: exact / core-exact match, token Jaccard, sequence ratio, character trigrams,
  skeleton and coarse-code similarity, no-space equality/containment, acronym match,
  extra words in each direction, minimally normalized name match.
- Name-word rarity: overlap weighted by how rare each word is in the index, and the rarest
  word of each name with no near-spelling in the other (separates "Blue Technology" /
  "Blue Food" from harmless extra words such as "Center").
- Address and numbers: exact match, token Jaccard, sequence ratio, number overlap/conflict,
  dropped digit, closeness, swapped digits, digit edits, state match/conflict, empty-address
  flags.
- Retrieval evidence and context: number and specificity of shared keys, found by name /
  address, retrieval score, best-candidate flag and gap to the best.

**Stage 1 model:** LightGBM (MIT licence), 400 trees, 63 leaves, learning rate 0.05, fixed
settings.

**Stage 2 (context re-scorer):** a second LightGBM (200 trees, 15 leaves, strong L2) over 33
features for every pair with stage-1 probability ≥ 0.02: the stage-1 probability, rank, gap to
the top candidate, best competing candidate, counts of strong candidates, similarity to the
business's other confident records (twins), the best probability any other S1 business gives
the same record and the margin over it, plus 17 stage-1 features. It starts from the stage-1
log-odds and only learns corrections, with monotone constraints (a stronger rival never raises
a score). It is trained on out-of-fold stage-1 probabilities only.

**Selection and assignment:** per business, the most likely candidate is kept if it reaches
threshold t, and any other candidate if it reaches threshold e; then each record stays only
with its most probable claimant.

**Threshold selection / evaluation protocol:** 20,000 training businesses are sampled; 20%
form an audit set never used for any decision. The other 80% get 5-fold out-of-fold
probabilities, on which both thresholds (and stage 2's thresholds, by cross-fitting) are
chosen to maximise macro F0.5. The final models are trained on all dev businesses and scored
once on the audit set. Rival S1 businesses for the audit set are scored from the whole
training S1 file, as at test time.

**Licensing:** all code and weights are new and MIT-licensed; LightGBM is MIT. No pretrained
model, external lookup, geocoding or data augmentation is used.

---

## 5. Results & Error Analysis

Held-out audit macro F0.5, medium setting (10,000 businesses, 1.5M-record pool, seed 7):

| Version | Audit F0.5 | India | US |
|---|---|---|---|
| Earlier version (first leaderboard submission) | 0.9743 | 0.964 | 0.981 |
| + transliteration, rarity and typo fixes | 0.9780 | 0.972 | 0.982 |
| + stage 2 context re-scorer (final) | 0.9839 | 0.979 | 0.987 |

- **Full-pool audit (final run: 20,000 businesses against all 10.3M training records,
  80 candidates):** stage 1 0.9607, stage 2 without rival features 0.9637, **stage 2 (submitted)
  0.9666**. The full pool is harder than the reduced validation pool, so these are lower
  than the medium numbers above; the stage-2 gain (+0.006) holds at full scale.
- **Test prediction:** 1,732,544 S1 businesses; 1,625,629 with at least one match; 5,536,666
  matches in total; 95,459 matches removed by global assignment; official validator passed.
- **Leaderboard:** first submission (earlier version) 0.94; final: [fill in].
- **Remaining errors:** true matches found but scored just below threshold (the largest
  group), matches never retrieved because every shared key is too common or the candidate
  limit cut them, and lookalike businesses at the same address. The full test pool is harder
  than the reduced validation pool, and France is unseen in training.

---

## 6. Conclusion
A transliteration-aware blocking stage, a pair classifier with rarity-weighted name features,
and a stacked context re-scorer that uses rank, twin and rival information gave the largest
measured gains, each validated on an untouched audit set. Next steps would be a learned
character-level similarity model for borderline pairs, better handling of very common names,
and validation on an unseen-country subset.

---

## Appendix

### A. Code Artefacts
Source: `code/business_entity_resolution/src/` (normalization and blocking in `blocking/`,
features, stage-1 model, `stage2.py`, `train.py`, `predict.py`). One command reproduces the
submission from the pipeline directory: `bash safe_run.sh submit` (full training, prediction,
official validation, output copied to `output/`); see the pipeline README for settings
(`CANDIDATES=80 OUTPUT_FROM=auto` were used). Requirements: Python 3.10+, `lightgbm`,
`numpy`.

### B. Additional Results
Per-business audit scores are saved in `anchor_scores.json`; `python3 -m src.compare_runs`
gives paired bootstrap intervals between runs, and `python3 -m src.show_errors` lists held-out
errors with names and addresses.
