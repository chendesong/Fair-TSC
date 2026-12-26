#!/bin/bash
# Drain evaluation (omegas 40-49) of g3 checkpoints whose training finished but whose evaluation step did not run.
# usage: RUNS="thresh:person:1 ..." SEEDS="24 25" bash eval_only.sh
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=idm
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; QD=$O/quick540_g3; NC=$O/nc_ref_fz2n
for r in $RUNS; do IFS=: read ism sc k <<< "$r"; NAME=g${ism}${sc}
  for s in $SEEDS; do d=$(ls -td $K/${NAME}_4x4_nyc_real_s${s}_g3w${k}_* | head -1)
    for e in 2000 2500 3000; do
      python -u evaluate_split.py --ckpt $d/ep_$e.pt --split val --omega-ids 40 41 42 43 44 45 46 47 48 49 --nc-dir ${NC}_mixed \
        --out-dir $QD/val_mixed_${NAME}_w${k}_s${s}/drain_ep$e --drain-max 1800 --method $NAME --train-seed $s > $QD/log_val_${NAME}_w${k}_s${s}_drain_ep$e.txt 2>&1 &
    done
  done
done; wait; touch $QD/DONE_eval_$(hostname -s)
