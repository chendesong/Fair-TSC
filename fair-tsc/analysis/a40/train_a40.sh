#!/bin/bash
# All-flow rerun: policy training (3000 episodes, checkpoints every 500) on the 40 training scenarios, then evaluation of this host's policies.
#   mappo = reward -COEF_util * waiting-time sum (the efficiency baseline); sen = that sum x (1 + Gini);
#   fit = FIT reward (Chen et al. 2021), k = window 10 / 50 / 100;  vf / vfr = VF-MAPPO (Liu et al. 2025), multiplier accumulated / reset every episode;
#   every other term P (suff, equal, thresh, prop, sac, maxmin) is added to the baseline: -COEF_util * sum - c_k * P.  suff with a 5th field = pedestrian line in s.
# usage: FROM=a TO=b [WAITFOR="file ..."] bash train_a40.sh   (lines a..b of quick540_a40/runs.txt: ism:scale:weight:seed[:line]); waits for quick540_a40/GO
source ~/sumo-rl/fair-tsc/analysis/a40/env_a40.sh || exit 1
H=$(hostname -s)
while [ ! -e $Q/GO ]; do [ -e $Q/NOT_CONVERGED ] || [ -e $Q/CALIB_FAILED ] && exit 0; sleep 60; done
for f in $WAITFOR; do while [ ! -e $f ]; do sleep 60; done; done
source $Q/coefs.env
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500} FAIR_TSC_NC_DIR=$NC
export FAIR_TSC_FAIRNESS_TYPE=grid
T=${TAGBASE:-a40}; RUNLIST=$(sed -n "${FROM},${TO}p" $Q/runs.txt); : > $Q/launched_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H base=$COEF_util_person_1 training: $(echo $RUNLIST)" >> $Q/pipeline.txt
for r in $RUNLIST; do IFS=: read ism sc k s line <<< "$r"
  case $ism in
    mappo) pre=gutilperson; sfx=""
      FAIR_TSC_GRID_ISM=util FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_util_person_1 FAIR_TSC_RUN_TAG=$T FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/mappo_w0_s$s.txt 2>&1 & ;;
    sen) pre=gsenperson; sfx=""
      FAIR_TSC_GRID_ISM=sen FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_sen_person_1 FAIR_TSC_RUN_TAG=$T FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/sen_w1_s$s.txt 2>&1 & ;;
    vf|vfr) pre=gutilpersonvf; sfx=$ism
      FAIR_TSC_GRID_ISM=util FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_util_person_1 FAIR_TSC_VF=1 FAIR_TSC_VF_LAM_RESET=$([ $ism = vfr ] && echo 1 || echo 0) \
      FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s python -u train_fair_tsc_cox_merged.py > $Q/${ism}_w0_s$s.txt 2>&1 & ;;
    fit) pre=gfitperson; sfx=k$k; W=$(echo 10 50 100 | cut -d" " -f$k)
      FAIR_TSC_GRID_ISM=fit FAIR_TSC_SCALE=person FAIR_TSC_FIT_W=$W FAIR_TSC_SHAPE_COEF=1 FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/fit_w${k}_s$s.txt 2>&1 & ;;
    *) pre=lw$ism$sc; sfx=${line:+p$line}k$k
      v=COEF_${ism}${line}_${sc}_$k; [ -n "${!v}" ] || { echo "no coefficient $v" >> $Q/pipeline.txt; continue; }
      FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_util_person_1 FAIR_TSC_SUFF_PED_LINE=${line:-40} \
      FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/${ism}${line}_w${k}_s$s.txt 2>&1 & ;;
  esac
  echo "$pre${sfx:+_$sfx} $s ${pre}_4x4_nyc_real_s${s}_$T${sfx}_" >> $Q/launched_$H.txt
  sleep ${GAP:-8}
done; wait
: > $Q/manifest_$H.txt
while read name s glob; do d=$(ls -d $K/${glob}2* 2>/dev/null | tail -1)
  [ -n "$d" ] && [ -e $d/ep_3000.pt ] && echo "$name $s $d" >> $Q/manifest_$H.txt || echo "[$(date +%d-%H:%M:%S)] $H INCOMPLETE $name s$s" >> $Q/pipeline.txt
done < $Q/launched_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H training done ($(wc -l < $Q/manifest_$H.txt) policies)" >> $Q/pipeline.txt; touch $Q/DONE_train_$H
[ -n "$NO_EVAL" ] || bash analysis/a40/eval_a40.sh $Q/manifest_$H.txt
