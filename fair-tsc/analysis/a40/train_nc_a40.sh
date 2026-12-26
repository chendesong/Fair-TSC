#!/bin/bash
# pi_NC of the all-flow rerun: IPPO s24, 3000 episodes on the 40 training scenarios, reward = sum of the current waiting times
# (a vehicle 1.5), no violations.  Checkpoint every 100 episodes.  Reward scale as in the 12-24 rerun (0.0161301).
source ~/sumo-rl/fair-tsc/analysis/a40/env_a40.sh || exit 1
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=100
export FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=util FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=0.0161301
FAIR_TSC_RUN_TAG=${NCTAG:-q540na} FAIR_TSC_SEED=24 python -u train_ippo_baseline.py > $Q/ippo_w_s24.txt 2>&1
touch $Q/TRAIN_DONE_w
