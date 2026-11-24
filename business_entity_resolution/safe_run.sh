#!/usr/bin/env bash
# Laptop-safe runner: stops the job BEFORE the disk fills or RAM runs out, keeps the Mac
# awake, runs at low priority, and deletes the large temporary index afterwards.
#
# Usage (from anywhere inside the repository):
#   bash code/business_entity_resolution/safe_run.sh small | medium | full | predict MODEL.json | submit
#   submit = full training, then prediction with that model, then copy both TSVs into output/
# Settings (put before the command, e.g.  ANCHORS=10000 WORKERS=6 bash .../safe_run.sh full):
MIN_FREE_GB="${MIN_FREE_GB:-8}"     # stop if free disk drops below this
MAX_RAM_GB="${MAX_RAM_GB:-6}"       # stop if the job (all its processes) uses more RAM than this
ANCHORS="${ANCHORS:-20000}"         # training businesses sampled in "full" mode
MODEL="${MODEL:-auto}"              # auto (LightGBM if installed) | lgbm | logistic
POOL="${POOL:-1500000}"             # "medium": how many target records to search (full data = 10.3M)
MEDIUM_ANCHORS="${MEDIUM_ANCHORS:-10000}"  # "medium": how many businesses to sample (20% become the audit set)
SEED="${SEED:-2026}"
COMPETITION="${COMPETITION:-1}"     # 1 = also measure global assignment against rival S1 (training only)
CANDIDATES="${CANDIDATES:-60}"      # candidates kept per business (more = better recall, slower)
STAGE2="${STAGE2:-1}"               # 1 = train/measure the stage-2 context re-scorer (needs COMPETITION=1)
OUTPUT_FROM="${OUTPUT_FROM:-stage1}" # submit: which prediction goes to output/: stage1 | stage2 | stage2_global | stage2_norival | stage2_norival_global | auto (stage 2 only if its audit beats stage 1 by 0.002)
EXCLUDE="${EXCLUDE-components}"     # feature groups to switch off (default: components; EXCLUDE= for none)                # which businesses are sampled/held out; change for a fresh holdout
CORES=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)
DEFAULT_WORKERS=$(( CORES > 3 ? CORES - 2 : 1 )); [ "$DEFAULT_WORKERS" -gt 8 ] && DEFAULT_WORKERS=8
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"   # CPU cores to use (default: all but 2, at most 8)
BYTES_PER_RECORD=2800               # measured ~1.8-2.5 KB of index per target record, plus margin

set -eo pipefail
die(){ echo; echo "STOPPED: $*"; exit 1; }
MODE="${1:-small}"; MODEL_JSON="$2"
if [ -z "$REPO" ]; then   # the repo: current folder or a parent, else search home
  d="$PWD"; while [ "$d" != "/" ]; do [ -f "$d/code/business_entity_resolution/src/train.py" ] && REPO="$d" && break; d=$(dirname "$d"); done
  if [ -z "$REPO" ]; then F=$(find "$HOME" -maxdepth 8 -path '*code/business_entity_resolution/src/train.py' -not -path '*/.Trash/*' 2>/dev/null | head -1 || true); REPO="${F%/code/business_entity_resolution/src/train.py}"; fi
fi
if [ -z "$DATA" ]; then   # the dataset folder (the one containing train/ and test/)
  T=$(find "$HOME/Desktop" "$HOME/Downloads" "$HOME/Documents" "$REPO" -maxdepth 6 -name train_source1.tsv -path '*/train/*' \
      -not -path '*/artifacts/*' 2>/dev/null | head -1 || true)
  [ -n "$T" ] && DATA=$(dirname "$(dirname "$T")")
fi
echo "Code:    $REPO"; echo "Dataset: $DATA"
CODE="$REPO/code/business_entity_resolution"
[ -s "$CODE/src/train.py" ] || die "Code not found (or empty) at $CODE — run git pull, or set REPO=/path/to/repo"
[ -f "$DATA/train/train_source1.tsv" ] || die "Dataset not found at $DATA (set DATA=/path/to/dataset)"
case "$MODEL_JSON" in ""|/*) ;; *) MODEL_JSON="$PWD/$MODEL_JSON" ;; esac
if [ "$MODE" = submit ]; then
  SELF="$CODE/safe_run.sh"; ROOT="${WORK_ROOT:-$CODE/artifacts}"
  echo "==== SUBMIT: step 1/2 full training ===="
  # Stage 2 needs rival scoring (competition) during training; without stage 2 it is skipped to save time.
  REPO="$REPO" DATA="$DATA" COMPETITION="${COMPETITION_FULL:-$STAGE2}" bash "$SELF" full || die "Full training failed; nothing submitted."
  M="$(ls -td "$ROOT"/full-*/ | head -1)model.json"
  echo "==== SUBMIT: step 2/2 prediction with $M ===="
  REPO="$REPO" DATA="$DATA" bash "$SELF" predict "$M" || die "Prediction failed; the trained model is kept at $M"
  P="$(ls -td "$ROOT"/predict-*/ | head -1)"
  mkdir -p "$REPO/output"
  if [ "$OUTPUT_FROM" = auto ]; then   # a stage-2 version only if its full-pool audit clearly beats stage 1
    OUTPUT_FROM=$(python3 -c "
import json; m = json.load(open('${M%model.json}metrics.json'))
best, name = m['audit_macro_f0.5_assigned'] + 0.002, 'stage1'
for v, s in (m.get('stage2') or {}).items():
    if s['audit'] > best: best, name = s['audit'], v
print(name)")
    echo "OUTPUT_FROM=auto chose: $OUTPUT_FROM"
  fi
  SRC="$P/output"; [ "$OUTPUT_FROM" = stage1 ] || SRC="$P/output/$OUTPUT_FROM"
  [ -f "$SRC/matching_results.tsv" ] || die "No $OUTPUT_FROM prediction at $SRC (was stage 2 trained?). Stage-1 files: $P/output"
  cp "$SRC/matching_results.tsv" "$SRC/candidate_pairs.tsv" "$REPO/output/"
  echo; echo "==== SUBMISSION READY ($OUTPUT_FROM) ===="
  echo "Upload: $REPO/output/matching_results.tsv   (candidate_pairs.tsv is next to it for the ZIP)"
  echo "All versions (already validated): $P/output/ (stage 1) and $P/output/stage2*/"
  python3 -c "
import json; m = json.load(open('${M%model.json}metrics.json'))
print('Full-pool audit: stage 1 %.4f' % m['audit_macro_f0.5'])
for v, s in (m.get('stage2') or {}).items():
    print('                 %s %.4f | %s_global %.4f' % (v, s['audit'], v, s['audit_global_thresholds']))"
  exit 0
fi
cd "$CODE"
RUN="${WORK_ROOT:-$CODE/artifacts}/$MODE-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN/tmp"
export TMPDIR="$RUN/tmp" SQLITE_TMPDIR="$RUN/tmp" PYTHONUNBUFFERED=1
free_gb(){ df -k "$RUN" | awk 'NR==2{printf "%d", $4/1048576}'; }
lines(){ local n=0 f; for f in "$@"; do n=$((n + $(wc -l < "$f"))); done; echo "$n"; }
TRAIN=(python3 -m src.train --data-dir "$DATA" --work-dir "$RUN" --model "$MODEL" --workers "$WORKERS" --seed "$SEED" --exclude-features "$EXCLUDE" --competition "$COMPETITION" --stage2 "$STAGE2" --max-candidates "$CANDIDATES")

case "$MODE" in
  small)  NEED_GB=2
          CMD=("${TRAIN[@]}" --max-anchors 200 --negative-limit 4000 --epochs 15) ;;
  medium) NEED_GB=$(( (POOL * BYTES_PER_RECORD) / 1073741824 + 1 ))
          CMD=("${TRAIN[@]}" --max-anchors "$MEDIUM_ANCHORS" --negative-limit "$POOL" --epochs 20) ;;
  full)   echo "Counting training records to estimate disk use..."
          NEED_GB=$(( $(lines "$DATA"/train/train_source2.tsv "$DATA"/train/train_source3.tsv) * BYTES_PER_RECORD / 1073741824 + 1 ))
          CMD=("${TRAIN[@]}" --max-anchors "$ANCHORS" --max-postings 200 --epochs 20) ;;
  predict) [ -f "$MODEL_JSON" ] || die "Give the model: bash safe_run.sh predict /path/to/model.json"
          echo "Counting test records to estimate disk use..."
          NEED_GB=$(( $(lines "$DATA"/test/test_source2.tsv "$DATA"/test/test_source3.tsv) * BYTES_PER_RECORD / 1073741824 + 2 ))
          CMD=(python3 -m src.predict --data-dir "$DATA" --model "$MODEL_JSON" --index "$RUN/test.sqlite"
               --output-dir "$RUN/output" --workers "$WORKERS")
          [ "${ALLOW_SMOKE:-0}" = 1 ] && CMD+=(--allow-smoke-model) ;;
  *) die "Use: small | medium | full | predict MODEL.json | submit" ;;
esac

FREE=$(free_gb)
echo "Free disk: ${FREE} GB | this step needs about ${NEED_GB} GB + ${MIN_FREE_GB} GB safety margin"
echo "RAM cap for the job: ${MAX_RAM_GB} GB | workers: $WORKERS of $CORES cores | output folder: $RUN"
if [ "$FREE" -lt $((NEED_GB + MIN_FREE_GB)) ]; then
  rm -rf "$RUN"
  die "Not enough free disk for '$MODE' (need ~$((NEED_GB + MIN_FREE_GB)) GB, have $FREE GB). Nothing was run.
Options: free up space, use an external drive (WORK_ROOT=/Volumes/YourDrive/primetime), or run this step on SageMaker."
fi

JOB=""
tree_rss_kb(){   # RAM of the job and all of its child processes (prediction workers)
  local total=0 p r
  for p in "$1" $(pgrep -P "$1" 2>/dev/null); do
    r=$(ps -o rss= -p "$p" 2>/dev/null | tr -d ' '); total=$((total + ${r:-0}))
  done
  echo "$total"
}
stop_job(){ [ -n "$JOB" ] || return 0; pkill -TERM -P "$JOB" 2>/dev/null || true; kill "$JOB" 2>/dev/null || true
            sleep 2; pkill -KILL -P "$JOB" 2>/dev/null || true; kill -9 "$JOB" 2>/dev/null || true; }
cleanup(){ rm -f "$RUN"/*.sqlite* ; rm -rf "$RUN/tmp" "$RUN/output/shards"; }
guarded(){  # run "$@" at low priority, keep the Mac awake, watch disk + RAM every 2 s
  nice -n 15 "$@" &
  JOB=$!
  command -v caffeinate >/dev/null && caffeinate -i -w "$JOB" &
  local reason=""
  while kill -0 "$JOB" 2>/dev/null; do
    if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then reason="free disk fell below ${MIN_FREE_GB} GB"
    elif [ "$(tree_rss_kb "$JOB")" -gt $((MAX_RAM_GB * 1048576)) ]; then reason="job RAM went above ${MAX_RAM_GB} GB"; fi
    if [ -n "$reason" ]; then
      stop_job; cleanup
      die "Safety stop: $reason. The job was stopped and its temporary files deleted. Your laptop is fine."
    fi
    sleep 2
  done
  local status=0; wait "$JOB" || status=$?; JOB=""; return $status
}

# Ctrl-C now stops the job and every worker it started (background jobs ignore Ctrl-C by themselves).
trap 'echo; echo "Interrupted - stopping the job and cleaning up"; stop_job; cleanup; exit 130' INT TERM
guarded "${CMD[@]}" || { cleanup; die "The job failed (see the error above). Temporary files deleted."; }

if [ "$MODE" = predict ]; then
  echo "Checking the submission files with the official validator..."
  # Without --check-ids: every ID comes straight from the test files, and that check needs many GB of RAM.
  guarded python3 -m src.submission.validate_submission --matching "$RUN/output/matching_results.tsv" \
    --candidate "$RUN/output/candidate_pairs.tsv" --test-dir "$DATA/test" || die "Validator reported problems (see above)."
  for V in stage2 stage2_global stage2_norival stage2_norival_global; do
    [ -f "$RUN/output/$V/matching_results.tsv" ] || continue
    echo "Checking the $V version..."
    guarded python3 -m src.submission.validate_submission --matching "$RUN/output/$V/matching_results.tsv" \
      --candidate "$RUN/output/$V/candidate_pairs.tsv" --test-dir "$DATA/test" || die "Validator reported problems in $V (see above)."
  done
fi
cleanup
[ "$MODE" = predict ] || [ -f "$RUN/model.json" ] || die "No model was produced. Is your code copy out of date? (git pull)"
echo; echo "==== DONE: $MODE ===="; ls -la "$RUN"
[ -f "$RUN/metrics.json" ] && echo "Inspect errors: python3 -m src.show_errors --run $RUN --data-dir $DATA | less" && python3 -c "
import json; m = json.load(open('$RUN/metrics.json'))
print('model:', m['model_type'], '| seed:', m['seed'], '| dev', m['dev_anchors'], '/ audit', m['audit_anchors'], 'businesses')
print('AUDIT F0.5 (honest): %.4f | with global assignment: %.4f' % (m['audit_macro_f0.5'], m['audit_macro_f0.5_assigned']))
print('dev out-of-fold F0.5: %.4f | thresholds: %s / %s' % (m['dev_oof_macro_f0.5'], m['threshold'], m['threshold_extra']))
print('recall dev/audit: %.4f / %.4f | oracle dev/audit: %.4f / %.4f' % (m['dev_candidate_recall'], m['audit_candidate_recall'], m['dev_oracle_macro_f0.5'], m['audit_oracle_macro_f0.5']))
print('audit by country:', {k: round(v, 4) for k, v in m['audit_by_country'].items()})
print('assignment:', m['assignment'])
print('dev misses:', m['dev_missed_matches'])
o = m.get('ownership')
for v, s in (m.get('stage2') or {}).items():
    print('%s: audit %.4f -> %.4f (stage 1 assigned -> %s) | global thresholds only: %.4f | dev %.4f -> %.4f | thresholds %s' % (v.upper(), m['audit_macro_f0.5_assigned'], s['audit'], v, s['audit_global_thresholds'], m['dev_oof_macro_f0.5'], s['dev_oof'], s['thresholds']))
if o: print('OWNERSHIP RULE: audit %.4f -> %.4f (base with rivals -> tuned) | dev %.4f -> %.4f | params %s | +%d matches on audit' % (o['audit_base'], o['audit_ownership'], o['dev_base'], o['dev_tuned'], o['params'], o['matches_added_on_audit']))"
[ -f "$RUN/metrics.json" ] && echo "Compare with an earlier run on the same seed/size: python3 -m src.compare_runs <old run folder> $RUN"
[ "$MODE" = predict ] && echo "Submission files: $RUN/output/  (copy them to the repo's output/ folder)"
echo "Free disk now: $(free_gb) GB"
