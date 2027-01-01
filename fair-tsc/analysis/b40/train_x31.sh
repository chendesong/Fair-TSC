#!/bin/bash
# 12-31: two extra trainings on the linear base (person queue), asked for by the user.
#   w12q / w12sen: a vehicle counts as 1.2 persons in the TRAINING reward instead of 1.5 (FAIR_TSC_PSI_OCC = FAIR_TSC_WAIT_VEH_W = 1.2):
#           w12q   pure efficiency, reward = -(1.2 x vehicle queue + pedestrian queue)            run name gptotperson_w12q0
#           w12sen linear Sen, the same queue x (1 + Gini of the waiting times, vehicles x 1.2)   run name gsenqperson_w12q
#           These two are also EVALUATED with vehicle = 1.2 persons (after_w12.sh -> eval_*_w12.sh; corrected 12-31 13:40, the
#           evaluation lines at the end of this file use 1.5 and were not run for them); the weight is not in the observation.
#   violrD: violations in the reward trained under violation model D (liu2022, waiting time only) instead of B:
#           reward = -(person queue) - w x (pedestrian violations at the intersection in the step);
#           w = k % of 7.64593 / 0.011612 (violations per intersection and step without a penalty under D: the 0.1273 of B times
#           12.33 / 135.16, the pure-efficiency violations per episode under D and B on the test set without vehicle red-light
#           running), rounded; k = 40 -> w = 263;  run name gptotperson_vd<w>
# Then evaluation: val/m0, test/m0 (eval_b40.sh), test mA mB mC (eval_abc.sh) and test mA2 (eval_a2.sh).
# usage: VAR=free RUNS=file [STAGE=x31] bash train_x31.sh      (lines: kind:pct:seed)
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
H=$(hostname -s); S=${STAGE:-x31}
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
export FAIR_TSC_FAIRNESS_TYPE=grid
: > $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training: $(cat $RUNS | tr '\n' ' ')" >> $Q/pipeline.txt
for r in $(cat $RUNS); do IFS=: read kind k s <<< "$r"
  case $kind in
    w12q) pre=gptotperson; sfx=w12q0
      FAIR_TSC_PSI_OCC=1.2 FAIR_TSC_WAIT_VEH_W=1.2 python -c "import config as C; assert C.PSI_OCC == 1.2 and C.WAIT_VEH_W == 1.2" || { echo "weight check failed"; exit 1; }
      FAIR_TSC_PSI_OCC=1.2 FAIR_TSC_WAIT_VEH_W=1.2 FAIR_TSC_GRID_BASE=queue FAIR_TSC_GRID_ISM=ptot FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=0 FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/x_${kind}_s$s.txt 2>&1 & ;;
    w12sen) pre=gsenqperson; sfx=w12q
      FAIR_TSC_PSI_OCC=1.2 FAIR_TSC_WAIT_VEH_W=1.2 FAIR_TSC_GRID_BASE=queue FAIR_TSC_GRID_ISM=senq FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=1 FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/x_${kind}_s$s.txt 2>&1 & ;;
    violrD) pre=gptotperson; w=$(python -c "print(round($k * 7.64593 / 0.011612 / 100))"); sfx=vd$w
      FAIR_TSC_VIOLATIONS=1 FAIR_TSC_VIOL_MODEL=liu2022 FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_VIOL_REWARD_COEF=$w \
      FAIR_TSC_GRID_BASE=queue FAIR_TSC_GRID_ISM=ptot FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=0 FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/x_${kind}_s$s.txt 2>&1 & ;;
    *) echo "unknown $r"; exit 1;;
  esac
  echo "${pre}_$sfx $s ${pre}_4x4_nyc_real_s${s}_$T${sfx}_" >> $Q/launched_${S}_$H.txt
  sleep ${GAP:-8}
done; wait
: > $Q/manifest_${S}_$H.txt
while read name s glob; do d=$(ls -d $K/${glob}2* 2>/dev/null | tail -1)
  [ -n "$d" ] && [ -e $d/ep_${LAST:-3000}.pt ] && echo "$name $s $d" >> $Q/manifest_${S}_$H.txt || echo "[$(date +%d-%H:%M:%S)] $H INCOMPLETE $name s$s" >> $Q/pipeline.txt
done < $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training done ($(wc -l < $Q/manifest_${S}_$H.txt) policies)" >> $Q/pipeline.txt
touch $Q/DONE_train_${S}_$H
[ -n "$NO_EVAL" ] && exit 0
JOBLIST="val:m0 test:m0" bash analysis/b40/eval_b40.sh $Q/manifest_${S}_$H.txt
bash analysis/b40/eval_abc.sh $Q/manifest_${S}_$H.txt
bash analysis/b40/eval_a2.sh $Q/manifest_${S}_$H.txt
touch $Q/DONE_all_${S}_$H
