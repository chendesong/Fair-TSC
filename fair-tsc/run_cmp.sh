#!/bin/bash
# Scale grid without a reference policy (12-16), 4x4, tag g2: reward = -(person queue) - coef * P (FAIRNESS_TYPE=grid).
#   STAGE=calib : mean of every P and of the queue under pi_NC (IPPO q540w, 20 train omegas) -> $QR/coefs.env
#                 coef of weight k = share_k * mean queue / mean P, shares 0.1 / 0.3 / 1.0 (w1 / w2 / w3);
#                 util person replaces the reward (one coef, mean equal to the queue reward).
#   STAGE=train : CELLS="equal:inter equal:phase ..." ; then val eval.
set -e
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl
cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=none
export FAIR_TSC_TOTAL_STEPS=${STEPS:-324000} FAIR_TSC_CONV_EVAL_EVERY_N=50
TAG=g3; O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; QD=$O/quick540_$TAG; mkdir -p $QD; NC=$O/nc_ref_fz2n
QR=$O/quick540_g2; mkdir -p $QR
export FAIR_TSC_NC_DIR=$NC
log(){ echo "[$(date +%H:%M:%S)] $(hostname -s) $*" | tee -a $QD/pipeline.txt; }
if [ "$STAGE" = calib ]; then
  IDS="0 1 2 3 4 10 11 12 13 14 20 21 22 23 24 30 31 32 33 34"
  IPPO=$(ls -td $K/ippo_4x4_nyc_real_s24_q540w_* | head -1)
  log "calibration under pi_NC ($IPPO)"
  FAIR_TSC_SUFF_PERSON=1 python -u evaluate_split.py --ckpt $IPPO/final.pt --split train --omega-ids $IDS --nc-dir $NC \
    --out-dir $QR/calib_nc --method ippo --train-seed 24 > $QR/calib_nc.txt 2>&1
  python - > $QR/coefs.env <<PY
import numpy as np, glob
import config as C
from fairness import GridPenalty
fs = sorted(glob.glob("$QR/calib_nc/steps/omega_*.npz")); assert len(fs) == 20
cells = [(i, s) for i in ("prior", "suff", "equal", "maxmin") for s in ("inter", "phase", "person")] + [("util", "person")]
acc = {c: [] for c in cells}; qs = []
for f in fs:
    z = dict(np.load(f)); raw = z["raw_rewards"]; qs.append(-raw.mean())
    for c in cells:
        g = GridPenalty(c[0], c[1], C.DELTA_TIME, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE)
        acc[c].append(np.mean([g.step(raw[t], {k: v[t] for k, v in z.items() if k not in ("agent_ids",) and v.shape[:1] == raw.shape[:1]}).mean() for t in range(raw.shape[0])]))
mq = np.mean(qs); print(f"MQ={mq:.6g}")
for c in cells:
    mp = np.mean(acc[c]); print(f"MP_{c[0]}_{c[1]}={mp:.6g}")
    if c[0] == "util":
        print(f"COEF_{c[0]}_{c[1]}_1={mq / mp:.6g}")
    else:
        for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_{c[0]}_{c[1]}_{k}={sh * mq / mp:.6g}")
PY
  cat $QR/coefs.env | tee -a $QD/pipeline.txt; exit 0
fi
source $O/quick540_g3/coefs_veh.env; source $QR/coefs.env; for sc in inter phase person; do for k in 1 2 3; do v=COEF_prior_person_$k; eval COEF_objsq_${sc}_$k=${!v}; done; done
SEEDS=${SEEDS:-24 25}
RUNS=""
for c in $CELLS; do ism=${c%%:*}; sc=${c##*:}
  { [ $ism = util ] || [ $ism = sen ]; } && WS="1" || WS=${WEIGHTS:-1 2 3}
  for k in $WS; do RUNS="$RUNS $ism:$sc:$k"; done
done
log "training:$RUNS"
for s in $SEEDS; do for r in $RUNS; do IFS=: read ism sc k <<< "$r"
  v=COEF_${ism}_${sc}_$k
  FAIR_TSC_FAIRNESS_TYPE=grid FAIR_TSC_GRID_ISM=$ism FAIR_TSC_SCALE=$sc FAIR_TSC_SHAPE_COEF=${!v} FAIR_TSC_RUN_TAG=${TAG}w$k FAIR_TSC_SEED=$s \
    python -u train_fair_tsc_cox_merged.py > $QD/g${ism}${sc}_w${k}_s$s.txt 2>&1 &
  sleep ${GAP:-10}
done; done
wait
if grep -ls Traceback $QD/g*_w?_s2?.txt; then log "training failed (see files above)"; fi
[ -n "$STEPS" ] && { log "smoke done"; exit 0; }
log "val eval (omegas 40-44)"
for r in $RUNS; do IFS=: read ism sc k <<< "$r"; NAME=g${ism}${sc}
  for s in $SEEDS; do
    d=$(ls -td $K/${NAME}_4x4_nyc_real_s${s}_${TAG}w${k}_* 2>/dev/null | head -1); [ -z "$d" ] && continue
    for e in 2000 2500 3000; do for dr in "" drain_; do
      [ -n "$dr" ] && DM="--drain-max 1800" || DM=""
      FAIR_TSC_VIOL_VEH_EFFECT=idm python -u evaluate_split.py --ckpt $d/ep_$e.pt --split val \
        --omega-ids 40 41 42 43 44 45 46 47 48 49 --nc-dir ${NC}_mixed --out-dir $QD/val_mixed_${NAME}_w${k}_s${s}/${dr}ep$e $DM \
        --method $NAME --train-seed $s > $QD/log_val_${NAME}_w${k}_s${s}_${dr}ep$e.txt 2>&1 &
    done; done
  done
  wait
done
log "done $(hostname -s)"; touch $QD/DONE_$(hostname -s)
