#!/bin/bash
# pi_NC for the 12-24 rerun: IPPO s24, 3000 episodes, no violations.  $1 = q (queue reward = people waiting, a vehicle 1.5)
# or w (sum of the current waiting times, a vehicle 1.5).  Checkpoint every 100 episodes for the convergence check.
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOLATIONS=0 FAIR_TSC_WAIT_VEH_W=1.5
export FAIR_TSC_TOTAL_STEPS=324000 FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=100
if [ $1 = w ]; then export FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=util FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=0.0161301; fi
FAIR_TSC_RUN_TAG=q540n$1 FAIR_TSC_SEED=24 python -u train_ippo_baseline.py > /home/ucemdc3/sumo-rl/outputs/quick540_w15/ippo_$1_s24.txt 2>&1
touch /home/ucemdc3/sumo-rl/outputs/quick540_w15/TRAIN_DONE_$1
