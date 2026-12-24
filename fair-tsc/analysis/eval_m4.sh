#!/bin/bash
# Evaluation under violation model 4 (12-23): Yang et al. 2015 joint model (logit on arrival + Weibull with frailty),
# FAIR_TSC_VIOL_MODEL=yang2015_joint.  The traffic-level limits of the logit are not in the paper: VOL_LOW / VOL_HIGH must be given
# (terciles of the per-lane flow at red arrivals under pi_NC, see quick540_m4/calib).
# Policies are the ones trained without any violation effect (manifest_all.txt) plus the pi_NC retrained without violations (q540cl);
# drain; omegas 40-49 (40-44 validation, 45-49 held out).
#   m4  = limits VOL_LOW / VOL_HIGH (default 0.25 / 0.75 veh per lane per minute = terciles under pi_NC, omegas 40-44)
#   m4n = the logit without the traffic level (every arrival counted as low traffic), to see what the assumption changes
# usage: PART=i NPART=n bash eval_m4.sh
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_VIOL_MODEL=yang2015_joint
O=~/sumo-rl/outputs; QT=$O/${QTDIR:-quick540_m4}; NC=$O/nc_ref_clean2; J=${JOBS:-18}; mkdir -p $QT/logs
n=0
( awk -v p=${PART:-0} -v m=${NPART:-1} 'NR % m == p' ${MANIFEST:-$O/quick540_clean/manifest_all.txt} | grep -v '^pi_NC '
  [ ${PART:-0} = 0 ] && echo "pi_NC 24 $(ls -td ~/sumo-rl/checkpoints/ippo_4x4_nyc_real_s24_q540cl_* | head -1)" ) | { while read name seed d; do
  for lv in ${LEVELS:-m4 m4n}; do
  export FAIR_TSC_VIOL_YANG_VOL_LOW=${VOL_LOW:-0.25} FAIR_TSC_VIOL_YANG_VOL_HIGH=${VOL_HIGH:-0.75}
  [ $lv = m4n ] && export FAIR_TSC_VIOL_YANG_VOL_LOW=1e9 FAIR_TSC_VIOL_YANG_VOL_HIGH=1e9
  for e in ${EPS:-2000 2500 3000}; do
    [ $name = pi_NC ] && [ $e != 3000 ] && continue
    out=$QT/$lv/${name}_s${seed}/drain_ep$e; [ -e $out/episode_rows.csv ] && continue
    ck=$d/ep_$e.pt; [ $name = pi_NC ] && ck=$d/final.pt
    python -u evaluate_split.py --ckpt $ck --split val --omega-ids ${OMEGAS:-40 41 42 43 44 45 46 47 48 49} --nc-dir $NC \
      --out-dir $out --drain-max 1800 --method $name --train-seed $seed > $QT/logs/${lv}_${name}_s${seed}_ep$e.txt 2>&1 &
    n=$((n + 1)); [ $((n % J)) -eq 0 ] && wait
  done
  done
done; wait; }; touch $QT/DONE_eval_$(hostname -s)_${PART:-0}
