#!/bin/bash
# 12-29: the other fairness terms on the linear base (person queue), so that every row of the table has the same base:
#   reward = -(person queue) - c * P,  P = suff (line 60 / 60 s), equal (Jain) or maxmin;  c * mean P = k % of the mean person queue
#   (7.64593; mean P from coefs.env, both under the square-waiting policy s24, as for linear + log);  k = 10 / 30 / 100
#   senq: reward = -(person queue) x (1 + Gini of the waiting times)
# Then evaluation: validation and test without violations, m8, and the violation models A / B / C.
# usage: VAR=free RUNS=file bash train_lin.sh      (lines: ism:pct:seed ; ism = suff / equal / maxmin / senq, pct ignored for senq)
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
source $Q/coefs.env
H=$(hostname -s); S=lin
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
export FAIR_TSC_FAIRNESS_TYPE=grid
: > $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training: $(cat $RUNS | tr '\n' ' ')" >> $Q/pipeline.txt
for r in $(cat $RUNS); do IFS=: read ism k s <<< "$r"
  case $ism in
    senq) pre=gsenqperson; sfx=q; c=1;;
    suff|equal|maxmin) pre=g${ism}person; sfx=qp$k; v=MP_${ism}_person; c=$(python -c "print($k * 7.64593 / ${!v} / 100)");;
    *) echo "unknown $r"; exit 1;;
  esac
  FAIR_TSC_GRID_BASE=queue FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$c FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
    python -u train_fair_tsc_cox_merged.py > $Q/lin_${ism}_w${k}_s$s.txt 2>&1 &
  echo "$pre${sfx:+_$sfx} $s ${pre}_4x4_nyc_real_s${s}_$T${sfx}_" >> $Q/launched_${S}_$H.txt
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
