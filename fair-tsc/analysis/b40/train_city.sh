#!/bin/bash
# 12-31: the seven rows of the paper table on another city (Hangzhou full flow VAR=hzf, Jinan full flow VAR=jnf), linear base (person queue).
# The weights are those of Manhattan (b40_free), not calibrated again on the city (user, 12-31):
#   pure    reward = -(person queue)                                                          gptotperson_q0
#   sen     reward = -(person queue) x (1 + Gini of the waiting times)                        gsenqperson_q
#   qlogp   linear + log, 40 %:  c = 40 % x 7.64593 / 2.55024                                 gptotperson_qp40
#   suff    sufficiency, lines 60 s (pedestrians) / 80 s (vehicles), 40 %: c = 40 % x 7.64593 / 0.319387   gsuffperson_qs40
#   equal   Jain, 40 %:     c = 40 % x 7.64593 / 0.435775                                     gequalperson_qp40
#   maxmin  max-min, 40 %:  c = 40 % x 7.64593 / 64.5028                                      gmaxminperson_qp40
#   violrD  pedestrian violations in the reward, trained under model D (liu2022), w = 263     gptotperson_vd263
# No violations in the training of the first six.  Then evaluation: val/m0, test/m0 (eval_b40.sh) and test nA nB nC nD (eval_nv.sh,
# the four pedestrian violation models, no vehicle red-light running).
# usage: VAR=hzf|jnf RUNS=file [STAGE=city] bash train_city.sh      (lines: kind:seed)
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
H=$(hostname -s); S=${STAGE:-city}; mkdir -p $Q/logs
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
export FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_BASE=queue FAIR_TSC_SCALE=person
: > $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training: $(cat $RUNS | tr '\n' ' ')" >> $Q/pipeline.txt
for r in $(cat $RUNS); do IFS=: read kind s <<< "$r"
  ex=""
  case $kind in
    pure)   pre=gptotperson;   sfx=q0;   ism=ptot;   c=0;;
    sen)    pre=gsenqperson;   sfx=q;    ism=senq;   c=1;;
    qlogp)  pre=gptotperson;   sfx=qp40; ism=ptot;   c=$(python -c "print(40 * 7.64593 / 2.55024 / 100)");;
    suff)   pre=gsuffperson;   sfx=qs40; ism=suff;   c=$(python -c "print(40 * 7.64593 / 0.319387 / 100)"); ex="FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=80";;
    equal)  pre=gequalperson;  sfx=qp40; ism=equal;  c=$(python -c "print(40 * 7.64593 / 0.435775 / 100)");;
    maxmin) pre=gmaxminperson; sfx=qp40; ism=maxmin; c=$(python -c "print(40 * 7.64593 / 64.5028 / 100)");;
    violrD) pre=gptotperson;   sfx=vd263; ism=ptot;  c=0; ex="FAIR_TSC_VIOLATIONS=1 FAIR_TSC_VIOL_MODEL=liu2022 FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_VIOL_REWARD_COEF=263";;
    *) echo "unknown $r"; exit 1;;
  esac
  env $ex FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SHAPE_COEF=$c FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
    python -u train_fair_tsc_cox_merged.py > $Q/c_${kind}_s$s.txt 2>&1 &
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
bash analysis/b40/eval_nv.sh $Q/manifest_${S}_$H.txt
touch $Q/DONE_all_${S}_$H
