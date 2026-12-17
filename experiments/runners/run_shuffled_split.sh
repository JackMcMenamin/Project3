#!/usr/bin/env bash
# Every --split-sentences result, rerun with each word's sentences shuffled
# (fixed seed per word) before the train/eval halves are taken. Earlier runs
# halved in harvest order, which puts earlier dump articles in train and later
# ones in eval. Checkpoints and results are tagged shuf_* so the harvest-order
# runs (sup_*) stay as they are. In order of what the paper needs first:
#
#   1. main configuration: pairs (RSR and control) and inflect, seeds 1-5
#   2. MEN and stem check on it
#   3. clean (RSR and control), seeds 1-5
#   4. SimVerb share arms with all THINGS: 0, 0.10, 0.33, 0.66, seeds 1-3
#   5. MEN on the share arms
#   6. Pereira RSA, seeds 1-3
#   7. GLUE on the main configuration, seeds 1-3
#   8. GPT-2 under the main configuration, seeds 1-3
#   9. GLUE on share33, seeds 1-3
#
# Resumable: a step that finished leaves a marker in $DONE and is skipped.
set -u
cd "$(dirname "$0")/../.." || exit 1

LOG=logs/shuffled_split
DONE=$LOG/done
mkdir -p "$DONE"
EVAL=experiments/rsr_pretraining
BERT=$EVAL/bert_rsr_continued_pretraining.py
POOL=artifacts/sentences_strict
export USE_TF=0

CLEAN="--exclude-simlex-pairs --split-sentences"
PAIRS="$CLEAN --sampler pairs --things-pairs 10000"
PAIRS_FULL="$CLEAN --sampler pairs"
MAIN="$PAIRS --inflect-verbs"

step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "$DONE/$name" ]; then echo "=== $name: done, skipping ==="; return; fi
  echo "=== $name: $(date '+%d %b %H:%M') ==="
  if "$@" > "$LOG/$name.log" 2>&1; then
    touch "$DONE/$name"; echo "  ok at $(date +%H:%M)"
  else
    echo "  FAILED (exit $?) at $(date +%H:%M), see $LOG/$name.log"
  fi
}

train() {  # train <regime> <arm> <seed> <flags...>
  local regime=$1 arm=$2 s=$3; shift 3
  step ${arm}_s$s python $BERT --regime $regime --lambda 0.7 --steps 2000 \
    --eval-every 100 --seed $s --sentences-dir $POOL --save-tag shuf_${arm}_s$s "$@"
}

runs() {  # runs <rsr_arm> <control_arm> <seeds...>
  local r=$1 c=$2; shift 2
  for s in "$@"; do printf "shuf_%s_s%s:shuf_%s_s%s " "$r" "$s" "$c" "$s"; done
}

# 1. main configuration
for s in 1 2 3 4 5; do
  train compare pairs $s $PAIRS
  train rsr inflect $s $MAIN
done

# 2. MEN and stem check
step men_main python $EVAL/eval_men_transfer.py --label shuf_main --runs $(runs inflect pairs 1 2 3 4 5)
step men_pairs python $EVAL/eval_men_transfer.py --label shuf_pairs --runs $(runs pairs pairs 1 2 3 4 5)
step stem_main python $EVAL/eval_strict_neither.py --runs $(runs inflect pairs 1 2 3 4 5)

# 3. clean
for s in 1 2 3 4 5; do train compare clean $s $CLEAN; done

# 4. SimVerb share arms
for s in 1 2 3; do
  train rsr pairs_full $s $PAIRS_FULL
  for share in 10 33 66; do train rsr share$share $s $PAIRS_FULL --simverb-share 0.$share; done
done

# 5. MEN on the share arms
step men_share python $EVAL/eval_men_transfer.py --label shuf_share \
  --runs $(runs pairs_full clean 1 2 3) $(runs share10 clean 1 2 3) \
         $(runs share33 clean 1 2 3) $(runs share66 clean 1 2 3)

# 6. brain RSA
for s in 1 2 3; do
  step brain_main_s$s bash -c "cd brain_and_glue && python src/eval_pereira_bert.py \
    --models vanilla=bert-base-uncased \
             mlm_control=../models/bert_baseline_shuf_pairs_s$s.pt \
             rsr=../models/bert_rsr_shuf_inflect_s$s.pt \
    --layers all --skip-2v2 --sup-config ../models/bert_rsr_shuf_inflect_s$s.json \
    --output-dir results/brain_shuf_main_s$s"
done

# 7. GLUE on the main configuration
for s in 1 2 3; do
  vanilla=""; [ $s = 1 ] && vanilla="vanilla=bert-base-uncased"
  step glue_main_s$s bash -c "cd brain_and_glue && python src/eval_downstream_bert.py \
    --models $vanilla mlm_control=../models/bert_baseline_shuf_pairs_s$s.pt \
             rsr=../models/bert_rsr_shuf_inflect_s$s.pt \
    --tasks mrpc rte cola stsb sst2 --seeds 1 2 3 \
    --output-dir results/downstream_shuf_main_s$s"
done

# 8. GPT-2, layer 6 as before
for s in 1 2 3; do
  step gpt2_main_s$s python $EVAL/gpt2_rsr_continued_pretraining.py \
    --regime compare --lambda 0.7 --steps 2000 --eval-every 100 --seed $s \
    --rsr-layer 6 --sentences-dir $POOL --save-tag shuf_main_s$s $MAIN
done

# 9. GLUE on share33
for s in 1 2 3; do
  step glue_share33_s$s bash -c "cd brain_and_glue && python src/eval_downstream_bert.py \
    --models mlm_control=../models/bert_baseline_shuf_clean_s$s.pt \
             rsr=../models/bert_rsr_shuf_share33_s$s.pt \
    --tasks mrpc rte cola stsb sst2 --seeds 1 2 3 \
    --output-dir results/downstream_shuf_share33_s$s"
done

echo "all steps attempted at $(date '+%d %b %H:%M')"
