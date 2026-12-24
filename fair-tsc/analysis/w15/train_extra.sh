#!/bin/bash
# 12-24 night: two more rows on the rerun setup (reward base = waiting-time sum, vehicle 1.5, no pedestrian violations, 3000 episodes).
#   maxmin : baseline - c_k * (longest waiting time in the network, vehicles and pedestrians), c_k = 10 / 30 / 100 % of the base under pi_NC
#   fit    : the FIT reward (Chen et al. 2021) replaces the reward; window W = 10 / 50 / 100 steps (the values of the paper's Fig. 7)
# usage: WHAT=maxmin|fit [SEEDS=..] [STEPS=..] [TAGX=t] bash train_extra.sh
source ~/sumo-rl/fair-tsc/analysis/w15/env_w15.sh || exit 1
source $Q/coefs.env
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500} FAIR_TSC_NC_DIR=$NC
export FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_SCALE=person
for s in ${SEEDS:-24 25 26 27 28 29 30 31}; do for k in ${KS:-1 2 3}; do
  if [ $WHAT = maxmin ]; then v=COEF_maxmin_person_$k; [ -n "${!v}" ] || exit 1
    FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_util_person_1 FAIR_TSC_GRID_ISM=maxmin FAIR_TSC_SHAPE_COEF=${!v} \
    FAIR_TSC_RUN_TAG=w15${TAGX}k$k FAIR_TSC_SEED=$s python -u train_fair_tsc_cox_merged.py > $Q/maxmin${TAGX}_w${k}_s$s.txt 2>&1 &
  else W=$(echo 10 50 100 | cut -d" " -f$k)
    FAIR_TSC_GRID_ISM=fit FAIR_TSC_FIT_W=$W FAIR_TSC_SHAPE_COEF=1 \
    FAIR_TSC_RUN_TAG=w15${TAGX}k$k FAIR_TSC_SEED=$s python -u train_fair_tsc_cox_merged.py > $Q/fit${TAGX}_w${k}_s$s.txt 2>&1 &
  fi; sleep 6
done; done; wait; touch $Q/DONE_extra_${WHAT}${TAGX}
