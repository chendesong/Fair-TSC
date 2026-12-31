#!/bin/bash
# 12-30: linear base (person queue), one common weight for every comparison method (user: 40 %):
#   reward = -(person queue) - c * P,  c * mean P = k % of the mean person queue (7.64593, square-waiting policy s24)
#   suff:   P = sum over waiting persons of [w - line]_+ / line, lines 60 s (pedestrians, FHWA-RD-98-106 table 14: LOS F > 60 s)
#           and 80 s (vehicles, HCM signalised intersections: LOS F > 80 s control delay); mean P = 0.319387 (calib_s6080, same policy
#           and scenarios as coefs.env, where the 60 / 60 lines give 0.543312); run name gsuffperson_qs<k>
#   equal (Jain), maxmin: mean P from coefs.env; run names g<ism>person_qp<k>
#   violr:  reward = -(person queue) - w * (pedestrian violations at the intersection in the step), trained under violation model B
#           (yang2015_joint, complete); w = k % of 7.64593 / 0.1273 (violations per intersection and step without a penalty), rounded;
#           run name gptotperson_vr<w>
# Then evaluation: eval_b40.sh (JOBLIST from the caller) and eval_abc.sh (LEVELS from the caller).
# usage: VAR=free RUNS=file [STAGE=u40] bash train_u40.sh      (lines: ism:pct:seed)
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
source $Q/coefs.env
MP_SUFF_6080=0.319387
H=$(hostname -s); S=${STAGE:-u40}
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=0 FAIR_TSC_SAVE_CKPT_EVERY_N=${SAVE:-500}
export FAIR_TSC_FAIRNESS_TYPE=grid
: > $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training: $(cat $RUNS | tr '\n' ' ')" >> $Q/pipeline.txt
for r in $(cat $RUNS); do IFS=: read ism k s <<< "$r"
  case $ism in
    suff) pre=gsuffperson; sfx=qs$k; c=$(python -c "print($k * 7.64593 / $MP_SUFF_6080 / 100)")
      FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=80 python -c "import config as C; assert C.SUFF_PED_LINE == 60 and C.SUFF_VEH_LINE == 80" || { echo "line check failed"; exit 1; }
      FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=80 FAIR_TSC_GRID_BASE=queue FAIR_TSC_GRID_ISM=suff FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$c FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/u_${ism}_w${k}_s$s.txt 2>&1 & ;;
    equal|maxmin) pre=g${ism}person; sfx=qp$k; v=MP_${ism}_person; c=$(python -c "print($k * 7.64593 / ${!v} / 100)")
      FAIR_TSC_GRID_BASE=queue FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=$c FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/u_${ism}_w${k}_s$s.txt 2>&1 & ;;
    violr) pre=gptotperson; w=$(python -c "print(round($k * 7.64593 / 0.1273 / 100))"); sfx=vr$w
      FAIR_TSC_VIOLATIONS=1 FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_VIOL_REWARD_COEF=$w \
      FAIR_TSC_GRID_BASE=queue FAIR_TSC_GRID_ISM=ptot FAIR_TSC_SCALE=person FAIR_TSC_SHAPE_COEF=0 FAIR_TSC_RUN_TAG=$T$sfx FAIR_TSC_SEED=$s \
        python -u train_fair_tsc_cox_merged.py > $Q/u_violr_w${k}_s$s.txt 2>&1 & ;;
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
