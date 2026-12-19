#!/bin/bash
# MAPPO seeds 26 / 27 (same settings as fz2n) and val/test eval of all four MAPPO seeds on omegas 40-49.
set -e
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl
cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=none
export FAIR_TSC_TOTAL_STEPS=324000 FAIR_TSC_RUN_TAG=fz2n FAIR_TSC_CONV_EVAL_EVERY_N=50
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; QD=$O/quick540_g2o; mkdir -p $QD; NC=$O/nc_ref_fz2n
export FAIR_TSC_NC_DIR=$NC
for s in 26 27; do
  FAIR_TSC_SEED=$s FAIR_TSC_FAIRNESS_TYPE=none python -u train_fair_tsc_cox_merged.py > $QD/mappo_s$s.txt 2>&1 &
  sleep 10
done
wait
for s in 24 25 26 27; do
  d=$(ls -td $K/mappo_4x4_nyc_real_s${s}_fz2n_* | head -1)
  for e in 2000 2500 3000; do
    FAIR_TSC_VIOL_VEH_EFFECT=idm python -u evaluate_split.py --ckpt $d/ep_$e.pt --split val \
      --omega-ids 40 41 42 43 44 45 46 47 48 49 --nc-dir ${NC}_mixed --out-dir $QD/val_mixed_mappo_w0_s${s}/drain_ep$e --drain-max 1800 \
      --method mappo --train-seed $s > $QD/log_val_mappo_s${s}_drain_ep$e.txt 2>&1 &
  done
done
wait
touch $QD/DONE_mappo
