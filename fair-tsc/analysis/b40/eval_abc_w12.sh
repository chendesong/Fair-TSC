#!/bin/bash
# 12-31 w12 variant: identical to eval_abc.sh except that a vehicle counts as 1.2 persons (for the policies trained with 1.2).
# 12-29: test-set evaluation under three pedestrian violation models with different mechanisms (config.py, VIOL_LIU / VIOL_YANG / VIOL_KOH).
#   mA = liu2022         waiting time only                                   (Liu, Alsaleh & Sayed 2022)
#   mB = yang2015_joint  crossing on arrival + waiting + other pedestrians   (Yang et al. 2015, complete; traffic limits 0.25 / 0.75)
#   mC = kohwong2014     traffic gaps, 18 % of the red arrivals ready to cross (Koh & Wong 2014)
# All three with vehicle red-light running by drivers who obey yellow (share 0.32), as in m8.  Nothing here touches training.
# usage: VAR=free bash eval_abc.sh <manifest file>      (lines: name seed checkpoint_dir)
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=all FAIR_TSC_WARMUP_SECONDS=900
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_WAIT_VEH_W=1.2 FAIR_TSC_PSI_OCC=1.2 FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=60
unset FAIR_TSC_NC_DIR
[ -z "$VAR" ] || source ~/sumo-rl/fair-tsc/analysis/b40/var_$VAR.sh || exit 1
O=~/sumo-rl/outputs; QT=${QDIR:-$O/quick540_b40}; J=${JOBS:-$(( $(nproc --all) / 2 ))}; mkdir -p $QT/logs
n=0
{ while read name seed d; do
  for lv in ${LEVELS:-mA mB mC}; do sp=test
    unset FAIR_TSC_VIOL_YANG_VOL_LOW FAIR_TSC_VIOL_YANG_VOL_HIGH FAIR_TSC_VIOL_MODEL FAIR_TSC_VIOL_YANG_ARRIVAL
    export FAIR_TSC_VIOLATIONS=1 FAIR_TSC_VEH_RLR=1 FAIR_TSC_VEH_RLR_YELLOW=end FAIR_TSC_VEH_RLR_SHARE=${RLR_SHARE:-0.32}
    case $lv in
      mA) export FAIR_TSC_VIOL_MODEL=liu2022;;
      mB) export FAIR_TSC_VIOL_MODEL=yang2015_joint FAIR_TSC_VIOL_YANG_VOL_LOW=0.25 FAIR_TSC_VIOL_YANG_VOL_HIGH=0.75 FAIR_TSC_VIOL_YANG_ARRIVAL=1;;
      mC) export FAIR_TSC_VIOL_MODEL=kohwong2014;;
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
echo "[$(date +%d-%H:%M:%S)] $(hostname -s) abc evaluation done: $1" >> $QT/pipeline.txt; touch $QT/DONE_abc_$(basename $1 .txt)
