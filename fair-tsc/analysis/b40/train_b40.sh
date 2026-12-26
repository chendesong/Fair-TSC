#!/bin/bash
# 12-25 rerun: policy training (3000 episodes, checkpoints every 500) on the 40 training scenarios, then evaluation of this host's policies.
#   mappo = reward -COEF_UTIL * waiting-time sum (baseline and efficiency reference); sen = that sum x (1 + Gini);
#   fit = FIT reward (Chen et al. 2021), k = window 10 / 50 / 100;
#   suff (line 60 s for pedestrians and vehicles), ptot (log of the total wait), prop (log per step), equal (Jain), maxmin:
#   added to the baseline, -COEF_UTIL * sum - c_k * P, c_k from coefs.env (calibrated under MAPPO).
# usage: RUNS=file FROM=a TO=b [NEED_GO=0] [MARK=name] [WAITFOR="file ..."] bash train_b40.sh    (lines: ism:scale:weight:seed)
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
H=$(hostname -s); RUNS=${RUNS:-$Q/runs.txt}; S=${STAGE:-s2}
if [ "${NEED_GO:-1}" = 1 ]; then
  while [ ! -e $Q/GO ]; do [ -e $Q/NOT_CONVERGED ] || [ -e $Q/CALIB_FAILED ] && exit 0; sleep 60; done
  source $Q/coefs.env
fi
for f in $WAITFOR; do while [ ! -e $f ]; do sleep 60; done; done
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
export FAIR_TSC_FAIRNESS_TYPE=grid
RUNLIST=$(sed -n "${FROM},${TO}p" $RUNS); : > $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training: $(echo $RUNLIST)" >> $Q/pipeline.txt
for r in $RUNLIST; do IFS=: read ism sc k s <<< "$r"
  case $ism in
    mappo) pre=gutilperson; sfx=""
      FAIR_TSC_GRID_ISM=util FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_UTIL FAIR_TSC_RUN_TAG=$T FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/mappo_w0_s$s.txt 2>&1 & ;;
    sen) pre=gsenperson; sfx=""
      FAIR_TSC_GRID_ISM=sen FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$COEF_sen_person_1 FAIR_TSC_RUN_TAG=$T FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/sen_w1_s$s.txt 2>&1 & ;;
    fit) pre=gfitperson; sfx=k$k; W=$(echo 10 50 100 | cut -d" " -f$k)
      FAIR_TSC_GRID_ISM=fit FAIR_TSC_SCALE=person FAIR_TSC_FIT_W=$W FAIR_TSC_SHAPE_COEF=1 FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/fit_w${k}_s$s.txt 2>&1 & ;;
    *) pre=lw$ism$sc; sfx=k$k
      v=COEF_${ism}_${sc}_$k; [ -n "${!v}" ] || { echo "[$(date +%d-%H:%M:%S)] $H no coefficient $v" >> $Q/pipeline.txt; continue; }
      FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_UTIL FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} \
      FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s python -u train_fair_tsc_cox_merged.py > $Q/${ism}_w${k}_s$s.txt 2>&1 & ;;
  esac
  echo "$pre${sfx:+_$sfx} $s ${pre}_4x4_nyc_real_s${s}_$T${sfx}_" >> $Q/launched_${S}_$H.txt
  sleep ${GAP:-8}
done; wait
: > $Q/manifest_${S}_$H.txt
while read name s glob; do d=$(ls -d $K/${glob}2* 2>/dev/null | tail -1)
  [ -n "$d" ] && [ -e $d/ep_${LAST:-3000}.pt ] && echo "$name $s $d" >> $Q/manifest_${S}_$H.txt || echo "[$(date +%d-%H:%M:%S)] $H INCOMPLETE $name s$s" >> $Q/pipeline.txt
done < $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training done ($(wc -l < $Q/manifest_${S}_$H.txt) policies)" >> $Q/pipeline.txt
touch $Q/DONE_train_${S}_$H; [ -n "$MARK" ] && touch $Q/$MARK
[ -n "$NO_EVAL" ] || bash analysis/b40/eval_b40.sh $Q/manifest_${S}_$H.txt
