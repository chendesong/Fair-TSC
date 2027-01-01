#!/bin/bash
# 12-31 w12 variant: identical to eval_a2.sh except that a vehicle counts as 1.2 persons (for the policies trained with 1.2).
# 12-30: test-set evaluation under the new violation model A (replaces liu2022 in the tables; B and C stay as in eval_abc.sh):
#   mA2 = yangsun2013   logit in the red time of the pedestrian signal and the time to wait (Yang & Sun 2013, Table 5, Model 5),
#                       evaluated step by step with the red elapsed so far (config.py, VIOL_YS)
# With vehicle red-light running by drivers who obey yellow (share 0.32), as in m8 / mB / mC.  Nothing here touches training.
# usage: VAR=free [JOBS=n] bash eval_a2.sh <manifest file>      (lines: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=all FAIR_TSC_WARMUP_SECONDS=900
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_WAIT_VEH_W=1.2 FAIR_TSC_PSI_OCC=1.2 FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=60
unset FAIR_TSC_NC_DIR FAIR_TSC_VIOL_YANG_VOL_LOW FAIR_TSC_VIOL_YANG_VOL_HIGH FAIR_TSC_VIOL_YANG_ARRIVAL
[ -z "$VAR" ] || source ~/sumo-rl/fair-tsc/analysis/b40/var_$VAR.sh || exit 1
export FAIR_TSC_VIOLATIONS=1 FAIR_TSC_VIOL_MODEL=yangsun2013 FAIR_TSC_VEH_RLR=1 FAIR_TSC_VEH_RLR_YELLOW=end FAIR_TSC_VEH_RLR_SHARE=${RLR_SHARE:-0.32}
O=~/sumo-rl/outputs; QT=${QDIR:-$O/quick540_b40}; J=${JOBS:-$(( $(nproc --all) / 2 ))}; mkdir -p $QT/logs
sp=test; lv=${LV:-mA2}; n=0
{ while read name seed d; do
    for e in ${EPS:-2000 2500 3000}; do
      out=$QT/$sp/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      python -u evaluate_split.py --ckpt $d/ep_$e.pt --split $sp ${OMEGAS:+--omega-ids $OMEGAS} \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${sp}_${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
done; wait; } < $1
echo "[$(date +%d-%H:%M:%S)] $(hostname -s) $lv evaluation done: $1" >> $QT/pipeline.txt; touch $QT/DONE_${lv}_$(basename $1 .txt)
