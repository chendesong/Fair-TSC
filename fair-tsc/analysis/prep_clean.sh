#!/bin/bash
# Violation-free training environment (12-21): pi_NC record and weight calibration with FAIR_TSC_VIOLATIONS=0.
# pi_NC itself is the existing IPPO checkpoint (reference policy only); its record and the calibration are redone without violations.
# Weights: c_k * mean P = 10 / 30 / 100 % of the mean person queue under pi_NC (as before).  sac keeps the earlier weights
# (its value is 0 under pi_NC by construction; it was calibrated under MAPPO).
set -e
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOLATIONS=0
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; QC=$O/quick540_clean; mkdir -p $QC; NC=$O/nc_ref_clean
IPPO=$(ls -td $K/ippo_4x4_nyc_real_s24_q540w_* | head -1)
bash record_nc_parallel.sh $IPPO/final.pt $NC > $QC/record_nc.txt 2>&1
IDS="0 1 2 3 4 10 11 12 13 14 20 21 22 23 24 30 31 32 33 34"
FAIR_TSC_SUFF_PERSON=1 python -u evaluate_split.py --ckpt $IPPO/final.pt --split train --omega-ids $IDS --nc-dir $NC \
  --out-dir $QC/calib_nc --method ippo --train-seed 24 > $QC/calib_nc.txt 2>&1
python - > $QC/coefs_clean.env <<PY
import numpy as np, glob
import config as C
from fairness import GridPenalty
fs = sorted(glob.glob("$QC/calib_nc/steps/omega_*.npz")); assert len(fs) == 20
cells = [("objsq", "person"), ("suff", "person"), ("equal", "person"), ("thresh", "person"), ("prop", "person"), ("sen", "person"), ("util", "person")]
acc = {c: [] for c in cells}; qs = []
for f in fs:
    z = dict(np.load(f)); raw = z["raw_rewards"]; qs.append(-raw.mean())
    for c in cells:
        g = GridPenalty(c[0], c[1], C.DELTA_TIME, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE, C.GRID_THRESH, C.GRID_SAC_TOL)
        acc[c].append(np.mean([g.step(raw[t], {k: v[t] for k, v in z.items() if k not in ("agent_ids",) and v.shape[:1] == raw.shape[:1]}).mean() for t in range(raw.shape[0])]))
mq = np.mean(qs); print(f"# violation-free pi_NC, 20 training omegas; viol total {0}"); print(f"MQ={mq:.6g}")
for c in cells:
    mp = np.mean(acc[c]); print(f"MP_{c[0]}_{c[1]}={mp:.6g}")
    if c[0] in ("util", "sen"): print(f"COEF_{c[0]}_{c[1]}_1={mq / mp:.6g}")
    else:
        for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_{c[0]}_{c[1]}_{k}={sh * mq / mp:.6g}")
PY
grep sac_inter $O/quick540_g3/coefs_veh.env >> $QC/coefs_clean.env
grep -c . $QC/coefs_clean.env; awk -F, 'NR>1{s+=$30;n++} END{print "violations in calib run:", s, "episodes", n}' $QC/calib_nc/episode_rows.csv
touch $QC/PREP_DONE
