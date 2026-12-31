#!/bin/bash
# 12-30: every method on the square base (sum of the current waiting times, coefficient COEF_UTIL), one common weight:
#   reward = -COEF_UTIL * (waiting-time sum) - c * P,  P = suff (line 60 / 60 s), equal (Jain) or maxmin;
#   c * mean P = k % of the base B (BASE and mean P from coefs.env, square-waiting policy s24), as for square + log (lwptotperson_p<k>)
#   violr: reward = -COEF_UTIL * (waiting-time sum) - w * (pedestrian violations at the intersection in the step), trained under
#   violation model B (yang2015_joint, complete); w = k % of B / 0.1273 (mean violations per intersection and step without a penalty:
#   220 per episode, gptotperson_vr0 seeds 24-28, last 1000 episodes), rounded
# Then evaluation: validation and test without violations, m8 (violr also validation under m4), and the violation models A / B / C.
# usage: VAR=free RUNS=file [STAGE=sq] bash train_sq.sh      (lines: ism:pct:seed ; ism = suff / equal / maxmin / violr)
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
source $Q/coefs.env
H=$(hostname -s); S=${STAGE:-sq}
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
export FAIR_TSC_FAIRNESS_TYPE=grid
: > $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training: $(cat $RUNS | tr '\n' ' ')" >> $Q/pipeline.txt
for r in $(cat $RUNS); do IFS=: read ism k s <<< "$r"
  case $ism in
    suff|equal|maxmin) pre=lw${ism}person; sfx=p$k; v=MP_${ism}_person; c=$(python -c "print($k * $BASE / ${!v} / 100)")
      FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_UTIL FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$c FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/sq_${ism}_w${k}_s$s.txt 2>&1 & ;;
    violr) pre=lwptotperson; w=$(python -c "print(round($k * $BASE / 0.1273 / 100))"); sfx=vr$w
      FAIR_TSC_VIOLATIONS=1 FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_VIOL_REWARD_COEF=$w \
      FAIR_TSC_GRID_BASE=wait FAIR_TSC_GRID_BASE_COEF=$COEF_UTIL FAIR_TSC_GRID_ISM=ptot FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=0 FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/sq_violr_w${k}_s$s.txt 2>&1 & ;;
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
bash analysis/b40/eval_b40.sh $Q/manifest_${S}_$H.txt
bash analysis/b40/eval_abc.sh $Q/manifest_${S}_$H.txt
