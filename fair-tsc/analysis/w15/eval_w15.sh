#!/bin/bash
# Evaluation of the 12-24 retrained policies (reward = waiting-time sum, vehicle 1.5; trained without pedestrian violations)
# and of the pi_NC retrained the same way (q540nw).  Drain; omegas 40-49 (40-44 validation, 45-49 held out).
#   m0 = no pedestrian violations
#   m1 = model 1 (mixed)                      m2 = model 2 (two features + following, Strasbourg level)
#   m3 = model 3 (zhu2021, no gap condition)  m4 = model 4 (yang2015_joint, traffic terciles 0.25 / 0.75)
# usage: PART=i NPART=n bash eval_w15.sh      (lines of quick540_w15/manifest.txt: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_WAIT_VEH_W=1.5 FAIR_TSC_GRID_SAC_BASIS=wait
O=~/sumo-rl/outputs; QT=$O/quick540_w15; NC=$O/nc_ref_w15; J=${JOBS:-18}; mkdir -p $QT/logs
n=0
awk -v p=${PART:-0} -v m=${NPART:-1} 'NR % m == p' $QT/manifest.txt | { while read name seed d; do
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
      python -u evaluate_split.py --ckpt $ck --split val --omega-ids ${OMEGAS:-40 41 42 43 44 45 46 47 48 49} --nc-dir $NC \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; }; touch $QT/DONE_eval_$(hostname -s)
