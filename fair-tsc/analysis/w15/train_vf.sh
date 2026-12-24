#!/bin/bash
# 12-24: VF-MAPPO (Liu et al., IEEE T-ITS 2025) on the MAPPO baseline of the rerun (reward -COEF_util * waiting-time sum).
# Constraint as in the paper: cost 1[longest vehicle wait at the intersection >= 120 s], vehicles only, discounted cost <= H_C = 0.5,
# Lagrange multiplier lambda_0 = 0.78, step 1e-3 (config.py VF_*).  Network, observation and PPO settings are those of the other rows.
# usage: SEEDS="24 25 ..." [TAG=w15vf] [STEPS=..] bash train_vf.sh
source ~/sumo-rl/fair-tsc/analysis/w15/env_w15.sh || exit 1
source $Q/coefs.env
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500} FAIR_TSC_NC_DIR=$NC
export FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=util FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_util_person_1 FAIR_TSC_VF=1
for s in ${SEEDS:-24 25 26 27 28 29 30 31}; do
  FAIR_TSC_RUN_TAG=${TAG:-w15vf} FAIR_TSC_SEED=$s python -u train_fair_tsc_cox_merged.py > $Q/${TAG:-w15vf}_s$s.txt 2>&1 &
  sleep 8
done; wait; touch $Q/DONE_${TAG:-w15vf}
