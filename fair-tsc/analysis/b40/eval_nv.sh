#!/bin/bash
# 12-30: test-set evaluation under the four pedestrian violation models WITHOUT vehicle red-light running (FAIR_TSC_VEH_RLR=0):
#   nA = yangsun2013     red time of the pedestrian signal + time to wait   (Yang & Sun 2013; as mA2 in eval_a2.sh)
#   nB = yang2015_joint  crossing on arrival + waiting + other pedestrians  (Yang et al. 2015, complete; as mB in eval_abc.sh)
#   nC = kohwong2014     traffic gaps                                       (Koh & Wong 2014; as mC)
#   nD = liu2022         waiting time only                                  (Liu, Alsaleh & Sayed 2022; as mA, the former A)
# Nothing here touches training.
# usage: VAR=free [JOBS=n] [LEVELS="nA nB nC nD"] bash eval_nv.sh <manifest file>      (lines: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=all FAIR_TSC_WARMUP_SECONDS=900
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_WAIT_VEH_W=1.5 FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=60
unset FAIR_TSC_NC_DIR
[ -z "$VAR" ] || source ~/sumo-rl/fair-tsc/analysis/b40/var_$VAR.sh || exit 1
O=~/sumo-rl/outputs; QT=${QDIR:-$O/quick540_b40}; J=${JOBS:-$(( $(nproc --all) / 2 ))}; mkdir -p $QT/logs
n=0
{ while read name seed d; do
  for lv in ${LEVELS:-nA nB nC nD}; do sp=test
    unset FAIR_TSC_VIOL_YANG_VOL_LOW FAIR_TSC_VIOL_YANG_VOL_HIGH FAIR_TSC_VIOL_MODEL FAIR_TSC_VIOL_YANG_ARRIVAL FAIR_TSC_VEH_RLR_YELLOW FAIR_TSC_VEH_RLR_SHARE
    export FAIR_TSC_VIOLATIONS=1 FAIR_TSC_VEH_RLR=0
    case $lv in
      nA) export FAIR_TSC_VIOL_MODEL=yangsun2013;;
      nB) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VIOL_YANG_ARRIVAL=1;;
      nC) export FAIR_TSC_VIOL_MODEL=kohwong2014;;
      nD) export FAIR_TSC_VIOL_MODEL=liu2022;;
      *) echo "unknown level $lv"; exit 1;;
    esac
    for e in ${EPS:-2000 2500 3000}; do
      out=$QT/$sp/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
      python -u evaluate_split.py --ckpt $d/ep_$e.pt --split $sp ${OMEGAS:+--omega-ids $OMEGAS} \
        --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${sp}_${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
      n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
    done
  done
done; wait; } < $1
echo "[$(date +%d-%H:%M:%S)] $(hostname -s) nv evaluation done: $1" >> $QT/pipeline.txt; touch $QT/DONE_nv_$(basename $1 .txt)
