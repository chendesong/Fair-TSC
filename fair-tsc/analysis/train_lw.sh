#!/bin/bash
# Fairness terms on the linear-wait base (12-21): training reward = -COEF_util * sum of individual waits - c * P.
# Same settings as run_cmp.sh; c = the weights calibrated before (c * P = 10 / 30 / 100 % of the base under pi_NC; the base
# has the same pi_NC mean as the queue reward by construction of COEF_util).  Training only.
# usage: RUNLIST="suff:person:1:24 sac:inter:2:25 ..." bash train_lw.sh     (ism:scale:weight:seed)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=none
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
O=~/sumo-rl/outputs; QD=$O/quick540_lw; mkdir -p $QD; export FAIR_TSC_NC_DIR=$O/nc_ref_fz2n
source $O/quick540_g3/coefs_veh.env; source $O/quick540_g2/coefs.env
for k in 1 2 3; do v=COEF_prior_person_$k; eval COEF_objsq_person_$k=${!v}; done
export FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_util_person_1
echo "[$(date +%H:%M:%S)] $(hostname -s) base=$FAIR_TSC_GRID_BASE_COEF training: $RUNLIST" >> $QD/pipeline.txt
for r in $RUNLIST; do IFS=: read ism sc k s <<< "$r"
  v=COEF_${ism}_${sc}_$k
  FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} FAIR_TSC_RUN_TAG=lww$k FAIR_TSC_SEED=$s \
    python -u train_fair_tsc_cox_merged.py > $QD/lw${ism}${sc}_w${k}_s$s.txt 2>&1 &
  sleep ${GAP:-8}
done; wait
echo "[$(date +%H:%M:%S)] $(hostname -s) done" >> $QD/pipeline.txt; touch $QD/DONE_$(hostname -s)
