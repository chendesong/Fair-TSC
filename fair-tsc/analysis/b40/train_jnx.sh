#!/bin/bash
# 1 Jan: Jinan full flow, pure efficiency and linear Sen continued from episode 3000 to 6000 (user: does Sen overtake with longer training?).
# Warm start from ep_3000.pt of the 12-31 runs (actor + critic; optimisers start fresh), same seed and scenario sequence; new run tags
# b40jnfq0x / b40jnfqx, so the 3000-episode runs are untouched.  Checkpoints every 500.  Then test m0 and nB at 3500 ... 6000.
# usage: bash train_jnx.sh
export VAR=jnf
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
H=$(hostname -s); S=jnx; mkdir -p $Q/logs
export FAIR_TSC_TOTAL_STEPS=648000 FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=500
export FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_BASE=queue FAIR_TSC_SCALE=person
: > $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training: pure, sen x seeds 24-28, 3000 -> 6000" >> $Q/pipeline.txt
for kind in pure sen; do
  case $kind in
    pure) pre=gptotperson; sfx=q0; ism=ptot; c=0;;
    sen)  pre=gsenqperson; sfx=q;  ism=senq; c=1;;
  esac
  for s in 24 25 26 27 28; do
    init=$(ls -d $K/${pre}_4x4_nyc_real_s${s}_$T${sfx}_2* | tail -1)/ep_3000.pt
    [ -e $init ] || { echo "no $init"; exit 1; }
    env FAIR_TSC_INIT_CKPT=$init FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SHAPE_COEF=$c FAIR_TSC_RUN_TAG=$T${sfx}x FAIR_TSC_SEED=$s \
      python -u train_fair_tsc_cox_merged.py > $Q/x_${kind}_s$s.txt 2>&1 &
    echo "${pre}_${sfx}x $s ${pre}_4x4_nyc_real_s${s}_$T${sfx}x_" >> $Q/launched_${S}_$H.txt
    sleep 8
  done
done; wait
: > $Q/manifest_${S}_$H.txt
while read name s glob; do d=$(ls -d $K/${glob}2* 2>/dev/null | tail -1)
  [ -n "$d" ] && [ -e $d/ep_6000.pt ] && echo "$name $s $d" >> $Q/manifest_${S}_$H.txt || echo "[$(date +%d-%H:%M:%S)] $H INCOMPLETE $name s$s" >> $Q/pipeline.txt
done < $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training done ($(wc -l < $Q/manifest_${S}_$H.txt) policies)" >> $Q/pipeline.txt
touch $Q/DONE_train_${S}_$H
export EPS="3500 4000 4500 5000 5500 6000"
JOBLIST="test:m0" bash analysis/b40/eval_b40.sh $Q/manifest_${S}_$H.txt
LEVELS=nB bash analysis/b40/eval_nv.sh $Q/manifest_${S}_$H.txt
touch $Q/DONE_all_${S}_$H
