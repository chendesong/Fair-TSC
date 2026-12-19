#!/bin/bash
# Calibration of the vehicle-only terms under pi_NC (12-19): coef_k = share_k * mean queue / mean P, shares 0.1 / 0.3 / 1.0.
set -e
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl
cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=none
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; QR=$O/quick540_g3; mkdir -p $QR; NC=$O/nc_ref_fz2n
IDS="0 1 2 3 4 10 11 12 13 14 20 21 22 23 24 30 31 32 33 34"
IPPO=$(ls -td $K/ippo_4x4_nyc_real_s24_q540w_* | head -1)
FAIR_TSC_SUFF_PERSON=1 python -u evaluate_split.py --ckpt $IPPO/final.pt --split train --omega-ids $IDS --nc-dir $NC \
  --out-dir $QR/calib_nc --method ippo --train-seed 24 > $QR/calib_nc.txt 2>&1
python - > $QR/coefs_veh.env <<PY
import numpy as np, glob
import config as C
from fairness import GridPenalty
fs = sorted(glob.glob("$QR/calib_nc/steps/omega_*.npz")); assert len(fs) == 20
cells = [("thresh", "veh"), ("maxmin", "veh"), ("equal", "veh"), ("prior", "person"), ("suff", "person"), ("util", "person")]
acc = {c: [] for c in cells}; qs = []; hit = []
for f in fs:
    z = dict(np.load(f)); raw = z["raw_rewards"]; qs.append(-raw.mean()); hit.append((z["veh_wait_max"] >= 120).mean())
    for c in cells:
        g = GridPenalty(c[0], c[1], C.DELTA_TIME, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE, C.GRID_THRESH)
        acc[c].append(np.mean([g.step(raw[t], {k: v[t] for k, v in z.items() if k not in ("agent_ids",) and v.shape[:1] == raw.shape[:1]}).mean() for t in range(raw.shape[0])]))
mq = np.mean(qs); print(f"MQ={mq:.6g}"); print(f"# share of intersection-steps with a vehicle waiting >= 120 s under pi_NC: {np.mean(hit):.4f}")
for c in cells:
    mp = np.mean(acc[c]); print(f"MP_{c[0]}_{c[1]}={mp:.6g}")
    if c[0] == "util": print(f"COEF_{c[0]}_{c[1]}_1={mq / mp:.6g}")
    else:
        for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_{c[0]}_{c[1]}_{k}={sh * mq / mp:.6g}")
PY
cat $QR/coefs_veh.env
