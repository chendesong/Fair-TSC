#!/bin/bash
# Evaluation under violation model 3 (12-22): Zhu, Sze & Bai 2021 (Hong Kong), Table 3 Model 1, FAIR_TSC_VIOL_MODEL=zhu2021.
#   m3  = the model alone: the person who decides to cross on arrival crosses in that step (no rule from another study)
#   m3g = the same decision, then the person waits for a 6.3 s gap (the rule models 1 and 2 use), for comparison
# Policies are the ones trained without any violation effect (manifest_all.txt); drain; omegas 40-44 by default (validation).
# usage: PART=i NPART=n bash eval_m3.sh      (lines of quick540_clean/manifest_all.txt: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_VIOL_MODEL=zhu2021
O=~/sumo-rl/outputs; QT=$O/${QTDIR:-quick540_m3}; NC=$O/nc_ref_clean; J=${JOBS:-18}; mkdir -p $QT/logs
n=0
awk -v p=${PART:-0} -v m=${NPART:-1} 'NR % m == p' ${MANIFEST:-$O/quick540_clean/manifest_all.txt} | while read name seed d; do
  for lv in ${LEVELS:-m3 m3g}; do
    export FAIR_TSC_VIOL_ZHU_GAP=0; [ $lv = m3g ] && export FAIR_TSC_VIOL_ZHU_GAP=1
    for e in ${EPS:-2000 2500 3000}; do
      out=$QT/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      ck=$d/ep_$e.pt; [ $name = pi_NC ] && ck=$d/final.pt
      python -u evaluate_split.py --ckpt $ck --split val --omega-ids ${OMEGAS:-40 41 42 43 44} --nc-dir $NC \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; touch $QT/DONE_eval_$(hostname -s)_${PART:-0}
