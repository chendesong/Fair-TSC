#!/bin/bash
# Training only (no evaluation), same settings as run_cmp.sh / run_obj_mappo.sh, for extra seeds (12-20).
# usage: RUNLIST="suff:person:1:28 mappo:x:0:28 ..." bash train_only.sh     (ism:scale:weight:seed; mappo = pure MAPPO)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=none
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=50
O=~/sumo-rl/outputs; QD=$O/quick540_g5; mkdir -p $QD; export FAIR_TSC_NC_DIR=$O/nc_ref_fz2n
source $O/quick540_g3/coefs_veh.env; source $O/quick540_g2/coefs.env
for k in 1 2 3; do v=COEF_prior_person_$k; eval COEF_objsq_person_$k=${!v}; done
echo "[$(date +%H:%M:%S)] $(hostname -s) training: $RUNLIST" >> $QD/pipeline.txt
for r in $RUNLIST; do IFS=: read ism sc k s <<< "$r"
  if [ $ism = mappo ]; then
    FAIR_TSC_RUN_TAG=g5 FAIR_TSC_SEED=$s FAIR_TSC_FAIRNESS_TYPE=none python -u train_fair_tsc_cox_merged.py > $QD/mappo_w0_s$s.txt 2>&1 &
  else
    v=COEF_${ism}_${sc}_$k
    FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} FAIR_TSC_RUN_TAG=g5w$k FAIR_TSC_SEED=$s \
      python -u train_fair_tsc_cox_merged.py > $QD/g${ism}${sc}_w${k}_s$s.txt 2>&1 &
  fi
  sleep ${GAP:-8}
done; wait
echo "[$(date +%H:%M:%S)] $(hostname -s) done" >> $QD/pipeline.txt; touch $QD/DONE_$(hostname -s)
