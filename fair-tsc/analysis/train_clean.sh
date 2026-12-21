#!/bin/bash
# Training in the violation-free environment (12-21, FAIR_TSC_VIOLATIONS=0); violation models are used at evaluation only.
# usage: RUNLIST="mappo:x:0:24 util:person:1:24 sen:person:1:24 suff:person:3:24 sac:inter:1:25 ..." bash train_clean.sh
#   mappo = queue reward; util = linear wait; sen = linear wait x (1 + Gini); every other term is added to the linear-wait base.
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOLATIONS=0
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
O=~/sumo-rl/outputs; QD=$O/quick540_clean; mkdir -p $QD; export FAIR_TSC_NC_DIR=$O/nc_ref_clean
source $QD/coefs_clean.env
echo "[$(date +%H:%M:%S)] $(hostname -s) training: $RUNLIST" >> $QD/pipeline.txt
for r in $RUNLIST; do IFS=: read ism sc k s <<< "$r"
  if [ $ism = mappo ]; then
    FAIR_TSC_RUN_TAG=cl FAIR_TSC_SEED=$s FAIR_TSC_FAIRNESS_TYPE=none python -u train_fair_tsc_cox_merged.py > $QD/mappo_w0_s$s.txt 2>&1 &
  elif [ $ism = util ] || [ $ism = sen ]; then
    v=COEF_${ism}_${sc}_$k
    FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} FAIR_TSC_RUN_TAG=clw$k FAIR_TSC_SEED=$s \
      python -u train_fair_tsc_cox_merged.py > $QD/g${ism}${sc}_w${k}_s$s.txt 2>&1 &
  else
    v=COEF_${ism}_${sc}_$k
    FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_util_person_1 \
    FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} FAIR_TSC_RUN_TAG=clw$k FAIR_TSC_SEED=$s \
      python -u train_fair_tsc_cox_merged.py > $QD/lw${ism}${sc}_w${k}_s$s.txt 2>&1 &
  fi
  sleep ${GAP:-8}
done; wait
echo "[$(date +%H:%M:%S)] $(hostname -s) done" >> $QD/pipeline.txt; touch $QD/DONE_$(hostname -s)
