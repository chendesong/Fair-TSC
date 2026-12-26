#!/bin/bash
# Evaluation of the linear-wait-base runs (tag lww, seeds 24-31, 12-21) under three violation models, drain, omegas 40-49.
# usage: PART=i NPART=n bash eval_lw.sh   (every n-th line of quick540_tf/manifest_lw.txt)
# old = mixed (the model used in training); tfA / tfB = two-feature model, see eval_tf.sh.
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_VEH_EFFECT=idm
O=~/sumo-rl/outputs; QT=$O/quick540_tf; NC=$O/nc_ref_fz2n; J=${JOBS:-18}
n=0
awk -v p=${PART:-0} -v m=${NPART:-1} 'NR % m == p' $QT/manifest_lw.txt | while read name seed d; do
  for lv in old tfA tfB; do
    unset FAIR_TSC_VIOL_TF_P_ALONE FAIR_TSC_VIOL_TF_P_GROUP; export FAIR_TSC_VIOL_MODEL=twofeat
    [ $lv = old ] && export FAIR_TSC_VIOL_MODEL=mixed
    [ $lv = tfB ] && export FAIR_TSC_VIOL_TF_P_ALONE=0.143 FAIR_TSC_VIOL_TF_P_GROUP=0.0284
    for e in 2000 2500 3000; do
      out=$QT/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      python -u evaluate_split.py --ckpt $d/ep_$e.pt --split val --omega-ids 40 41 42 43 44 45 46 47 48 49 --nc-dir ${NC}_mixed \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; touch $QT/DONE_lw_$(hostname -s)_${PART:-0}
