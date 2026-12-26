#!/bin/bash
# Evaluation of the all-flow rerun: every policy on validation (scenarios 40-49) and test (50-81), drained;
# checkpoints 2000 / 2500 / 3000 (pi_NC: final).  Levels as in analysis/w15/eval_w15.sh:
#   m0 = no pedestrian violations, m1 = mixed, m2 = two features + following, m3 = zhu2021 (no gap condition), m4 = yang2015_joint
# usage: bash eval_a40.sh <manifest file>      (lines: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=all FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_WAIT_VEH_W=1.5 FAIR_TSC_GRID_SAC_BASIS=wait
O=~/sumo-rl/outputs; QT=${QDIR:-$O/quick540_a40}; NC=${NCDIR:-$O/nc_ref_a40}; J=${JOBS:-$(( $(nproc --all) / 2 ))}; mkdir -p $QT/logs
n=0
{ while read name seed d; do
  for lv in ${LEVELS:-m0 m1 m2 m3 m4}; do
    unset FAIR_TSC_VIOL_TF_P_ALONE FAIR_TSC_VIOL_TF_P_GROUP FAIR_TSC_VIOL_TF_EXTRA_OR FAIR_TSC_VIOL_TF_RATE FAIR_TSC_VIOL_TF_FOLLOW_OR FAIR_TSC_VIOL_TF_FOLLOW_RATE
    unset FAIR_TSC_VIOL_ZHU_GAP FAIR_TSC_VIOL_YANG_VOL_LOW FAIR_TSC_VIOL_YANG_VOL_HIGH FAIR_TSC_VIOL_MODEL
    export FAIR_TSC_VIOLATIONS=1
    case $lv in
      m0) export FAIR_TSC_VIOLATIONS=0;;
      m1) export FAIR_TSC_VIOL_MODEL=mixed;;
      m2) export FAIR_TSC_VIOL_MODEL=twofeat FAIR_TSC_VIOL_TF_RATE=0 FAIR_TSC_VIOL_TF_EXTRA_OR=0.756 FAIR_TSC_VIOL_TF_FOLLOW_OR=6.27 FAIR_TSC_VIOL_TF_FOLLOW_RATE=0.181 FAIR_TSC_VIOL_TF_P_ALONE=0.592 FAIR_TSC_VIOL_TF_P_GROUP=0.182;;
      m3) export FAIR_TSC_VIOL_MODEL=zhu2021 FAIR_TSC_VIOL_ZHU_GAP=0;;
      m4) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75;;
    esac
    for e in ${EPS:-2000 2500 3000}; do
      [ $name = pi_NC ] && [ $e != 3000 ] && continue
      out=$QT/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      ck=$d/ep_$e.pt; [ $name = pi_NC ] && ck=$d/final.pt
      python -u evaluate_split.py --ckpt $ck --split ${SPLIT:-val,test} --nc-dir $NC \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; } < $1
echo "[$(date +%d-%H:%M:%S)] $(hostname -s) evaluation done: $1" >> $QT/pipeline.txt; touch $QT/DONE_eval_$(basename $1 .txt)
