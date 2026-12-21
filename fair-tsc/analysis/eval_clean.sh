#!/bin/bash
# Evaluation of the policies trained without violations (12-21), drain, omegas 40-49, three violation settings:
#   m1  = model 1 (mixed: crossing rises with the waiting time)
#   m2A = model 2 (two features + following, no waiting-time term), Strasbourg fit
#   m2B = model 2 with the alone level 0.143 (Yang et al. 2015), same odds ratios and following
# usage: PART=i NPART=n bash eval_clean.sh      (lines of quick540_clean/manifest.txt: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_VEH_EFFECT=idm
O=~/sumo-rl/outputs; QT=$O/quick540_clean; NC=$O/nc_ref_clean; J=${JOBS:-18}; mkdir -p $QT/logs
n=0
awk -v p=${PART:-0} -v m=${NPART:-1} 'NR % m == p' ${MANIFEST:-$QT/manifest.txt} | while read name seed d; do
  for lv in ${LEVELS:-m1 m2A m2B}; do
    unset FAIR_TSC_VIOL_TF_P_ALONE FAIR_TSC_VIOL_TF_P_GROUP FAIR_TSC_VIOL_TF_EXTRA_OR FAIR_TSC_VIOL_TF_RATE FAIR_TSC_VIOL_TF_FOLLOW_OR FAIR_TSC_VIOL_TF_FOLLOW_RATE
    if [ $lv = m1 ]; then export FAIR_TSC_VIOL_MODEL=mixed
    else
      export FAIR_TSC_VIOL_MODEL=twofeat FAIR_TSC_VIOL_TF_RATE=0 FAIR_TSC_VIOL_TF_EXTRA_OR=0.756 FAIR_TSC_VIOL_TF_FOLLOW_OR=6.27 FAIR_TSC_VIOL_TF_FOLLOW_RATE=0.181
      [ $lv = m2A ] && export FAIR_TSC_VIOL_TF_P_ALONE=0.592 FAIR_TSC_VIOL_TF_P_GROUP=0.182
      [ $lv = m2B ] && export FAIR_TSC_VIOL_TF_P_ALONE=0.143 FAIR_TSC_VIOL_TF_P_GROUP=0.025
    fi
    for e in ${EPS:-2000 2500 3000}; do
      out=$QT/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      ck=$d/ep_$e.pt; [ $name = pi_NC ] && ck=$d/final.pt
      python -u evaluate_split.py --ckpt $ck --split val --omega-ids ${OMEGAS:-40 41 42 43 44 45 46 47 48 49} --nc-dir $NC \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; touch $QT/DONE_eval_$(hostname -s)_${PART:-0}
