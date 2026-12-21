#!/bin/bash
# Violation model 2 (12-21): two features only, no waiting-time term (FAIR_TSC_VIOL_TF_RATE=0).
#   A pedestrian arriving on red decides once: P = p(n), n = pedestrians already waiting at the crosswalk; same gap rule.
# Re-evaluation of all trained checkpoints (manifest.txt, manifest_g5.txt, manifest_lw.txt), drain, omegas 40-49.
# usage: PART=i NPART=n bash eval_tf0.sh
# levels: tf0A = Strasbourg fit (alone 0.667, group 0.26); tf0B = alone 0.143 (Yang et al. 2015 level), group 0.0284.
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_MODEL=twofeat FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_VIOL_TF_RATE=0
O=~/sumo-rl/outputs; QT=$O/quick540_tf; NC=$O/nc_ref_fz2n; J=${JOBS:-20}
n=0
cat $QT/manifest.txt $QT/manifest_g5.txt $QT/manifest_lw.txt | awk -v p=${PART:-0} -v m=${NPART:-1} 'NR % m == p' | while read name seed d; do
  for lv in tf0A tf0B; do
    [ $lv = tf0B ] && export FAIR_TSC_VIOL_TF_P_ALONE=0.143 FAIR_TSC_VIOL_TF_P_GROUP=0.0284 || unset FAIR_TSC_VIOL_TF_P_ALONE FAIR_TSC_VIOL_TF_P_GROUP
    for e in 2000 2500 3000; do
      out=$QT/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      ck=$d/ep_$e.pt; [ $name = pi_NC ] && ck=$d/final.pt
      python -u evaluate_split.py --ckpt $ck --split val --omega-ids 40 41 42 43 44 45 46 47 48 49 --nc-dir ${NC}_mixed \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; touch $QT/DONE_tf0_$(hostname -s)_${PART:-0}
