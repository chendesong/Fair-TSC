#!/bin/bash
# 12-31 w12 variant: identical to eval_b40.sh except that a vehicle counts as 1.2 persons (for the policies trained with 1.2).
# Evaluation of the 12-25 rerun, drained; checkpoints 2000 / 2500 / 3000.  No vehicle red-light running anywhere.
#   validation (scenarios 40-49): no violations only (m0) -- used to choose the weight of each term
#   test (scenarios 50-81): m0 = no pedestrian violations, m1 = mixed, m2 = two features + following,
#                           m3 = zhu2021 (no gap condition), m4 = yang2015_joint (traffic limits 0.25 / 0.75)
#                           m8 (12-28, the model reported from now on) = yang2015_joint without crossing on arrival + vehicle red-light
#                           running by drivers who obey yellow (share 0.32 = 4.2 per 1000 vehicles under pure efficiency, high flow)
# The violation models touch neither training nor the choice of the weight.
# usage: bash eval_b40.sh <manifest file>      (lines: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=all FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_WAIT_VEH_W=1.2 FAIR_TSC_PSI_OCC=1.2 FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=60
unset FAIR_TSC_NC_DIR
[ -z "$VAR" ] || source ~/sumo-rl/fair-tsc/analysis/b40/var_$VAR.sh || exit 1
O=~/sumo-rl/outputs; QT=${QDIR:-$O/quick540_b40}; J=${JOBS:-$(( $(nproc --all) / 2 ))}; mkdir -p $QT/logs
n=0
{ while read name seed d; do
  for job in ${JOBLIST:-val:m0 test:m0 test:m8}; do sp=${job%%:*}; lv=${job##*:}
    unset FAIR_TSC_VIOL_TF_P_ALONE FAIR_TSC_VIOL_TF_P_GROUP FAIR_TSC_VIOL_TF_EXTRA_OR FAIR_TSC_VIOL_TF_RATE FAIR_TSC_VIOL_TF_FOLLOW_OR FAIR_TSC_VIOL_TF_FOLLOW_RATE
    unset FAIR_TSC_VIOL_ZHU_GAP FAIR_TSC_VIOL_YANG_VOL_LOW FAIR_TSC_VIOL_YANG_VOL_HIGH FAIR_TSC_VIOL_MODEL
    unset FAIR_TSC_VIOL_YANG_ARRIVAL FAIR_TSC_VEH_RLR_YELLOW FAIR_TSC_VEH_RLR_SHARE; export FAIR_TSC_VEH_RLR=0
    export FAIR_TSC_VIOLATIONS=1
    case $lv in
      m0) export FAIR_TSC_VIOLATIONS=0;;
      m1) export FAIR_TSC_VIOL_MODEL=mixed;;
      m2) export FAIR_TSC_VIOL_MODEL=twofeat FAIR_TSC_VIOL_TF_RATE=0 FAIR_TSC_VIOL_TF_EXTRA_OR=0.756 FAIR_TSC_VIOL_TF_FOLLOW_OR=6.27 FAIR_TSC_VIOL_TF_FOLLOW_RATE=0.181 FAIR_TSC_VIOL_TF_P_ALONE=0.592 FAIR_TSC_VIOL_TF_P_GROUP=0.182;;
      m3) export FAIR_TSC_VIOL_MODEL=zhu2021 FAIR_TSC_VIOL_ZHU_GAP=0;;
      m4) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75;;
      m5) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VIOL_YANG_ARRIVAL=0;;   # 12-28: m4 without crossing on arrival
      m6) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VEH_RLR=1;;          # 12-28: m4 + vehicle red-light running
      m7) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VIOL_YANG_ARRIVAL=0 FAIR_TSC_VEH_RLR=1;;   # 12-28: m5 + vehicle red-light running
      m8) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VIOL_YANG_ARRIVAL=0 FAIR_TSC_VEH_RLR=1 FAIR_TSC_VEH_RLR_YELLOW=end FAIR_TSC_VEH_RLR_SHARE=${RLR_SHARE:-0.32};;   # 12-28: m7, drivers obey yellow
    esac
    for e in ${EPS:-2000 2500 3000}; do
      out=$QT/$sp/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      python -u evaluate_split.py --ckpt $d/ep_$e.pt --split $sp ${OMEGAS:+--omega-ids $OMEGAS} \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${sp}_${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; } < $1
echo "[$(date +%d-%H:%M:%S)] $(hostname -s) evaluation done: $1" >> $QT/pipeline.txt; touch $QT/DONE_eval_$(basename $1 .txt)
