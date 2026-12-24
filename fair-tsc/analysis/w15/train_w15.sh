#!/bin/bash
# 12-24 rerun: policy training (3000 episodes, checkpoints every 500), violation-free, vehicle = 1.5 persons.
#   mappo = reward -COEF_util * waiting-time sum (the efficiency baseline); sen = that sum x (1 + Gini);
#   every other term P is added to the baseline: -COEF_util * sum - c_k * P.   suff with a 4th field = pedestrian line in s (30 / 50).
# usage: FROM=a TO=b bash train_w15.sh     (lines a..b of quick540_w15/runs.txt: ism:scale:weight:seed[:line]); waits for quick540_w15/GO
source ~/sumo-rl/fair-tsc/analysis/w15/env_w15.sh || exit 1
while [ ! -e $Q/GO ]; do [ -e $Q/NOT_CONVERGED ] || [ -e $Q/CALIB_FAILED ] && exit 0; sleep 60; done
source $Q/coefs.env
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500} FAIR_TSC_NC_DIR=$NC
export FAIR_TSC_FAIRNESS_TYPE=grid
RUNLIST=$(sed -n "${FROM},${TO}p" $Q/runs.txt)
echo "[$(date +%H:%M:%S)] $(hostname -s) base=$COEF_util_person_1 training: $(echo $RUNLIST)" >> $Q/pipeline.txt
for r in $RUNLIST; do IFS=: read ism sc k s line <<< "$r"
  if [ $ism = mappo ]; then
    FAIR_TSC_GRID_ISM=util FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_util_person_1 FAIR_TSC_RUN_TAG=w15 FAIR_TSC_SEED=$s \
      python -u train_fair_tsc_cox_merged.py > $Q/mappo_w0_s$s.txt 2>&1 &
  elif [ $ism = sen ]; then
    FAIR_TSC_GRID_ISM=sen FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_sen_person_1 FAIR_TSC_RUN_TAG=w15 FAIR_TSC_SEED=$s \
      python -u train_fair_tsc_cox_merged.py > $Q/sen_w1_s$s.txt 2>&1 &
  else
    v=COEF_${ism}${line}_${sc}_$k; [ -n "${!v}" ] || { echo "no coefficient $v" >> $Q/pipeline.txt; continue; }
    FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_util_person_1 FAIR_TSC_SUFF_PED_LINE=${line:-40} \
    FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} FAIR_TSC_RUN_TAG=w15${line:+p$line}k$k FAIR_TSC_SEED=$s \
      python -u train_fair_tsc_cox_merged.py > $Q/${ism}${line}_w${k}_s$s.txt 2>&1 &
  fi
  sleep ${GAP:-8}
done; wait
echo "[$(date +%H:%M:%S)] $(hostname -s) done" >> $Q/pipeline.txt; touch $Q/DONE_train_$(hostname -s)
