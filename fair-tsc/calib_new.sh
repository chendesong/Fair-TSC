#!/bin/bash
# Calibration of prop / sen (under pi_NC) and sac (under MAPPO, since its value is 0 under pi_NC by construction), 12-19.
set -e
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl
cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=none
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; QR=$O/quick540_g3; NC=$O/nc_ref_fz2n
IDS="0 1 2 3 4 10 11 12 13 14 20 21 22 23 24 30 31 32 33 34"
IPPO=$(ls -td $K/ippo_4x4_nyc_real_s24_q540w_* | head -1)
FAIR_TSC_SUFF_PERSON=1 python -u evaluate_split.py --ckpt $IPPO/final.pt --split train --omega-ids $IDS --nc-dir $NC \
  --out-dir $QR/calib_nc2 --method ippo --train-seed 24 > $QR/calib_nc2.txt 2>&1 &
for s in 24 25; do d=$(ls -td $K/mappo_4x4_nyc_real_s${s}_fz2n_* | head -1)
  python -u evaluate_split.py --ckpt $d/ep_3000.pt --split train --omega-ids $IDS --nc-dir $NC \
    --out-dir $QR/calib_mappo_s$s --method mappo --train-seed $s > $QR/calib_mappo_s$s.txt 2>&1 &
done; wait
python - >> $QR/coefs_veh.env <<PY
import numpy as np, glob, os
import config as C
from fairness import GridPenalty
from nc_reference import record_path
def run(g, z, ref=None):
    raw = z["raw_rewards"]
    if ref is not None: g.set_reference(ref)
    g.reset()
    return np.mean([g.step(raw[t], {k: v[t] for k, v in z.items() if k not in ("agent_ids",) and v.shape[:1] == raw.shape[:1]}).mean() for t in range(raw.shape[0])])
G = lambda i, s: GridPenalty(i, s, C.DELTA_TIME, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE, C.GRID_THRESH, C.GRID_SAC_TOL)
fs = sorted(glob.glob("$QR/calib_nc2/steps/omega_*.npz")); assert len(fs) == 20
qs, pr, se, ut = [], [], [], []
for f in fs:
    z = dict(np.load(f)); qs.append(-z["raw_rewards"].mean()); pr.append(run(G("prop", "person"), z)); se.append(run(G("sen", "person"), z)); ut.append(run(G("util", "person"), z))
mq = np.mean(qs)
print(f"# 12-19 prop (tau {C.GRID_TAU} s) and sen under pi_NC, MQ {mq:.6g}, util check {mq / np.mean(ut):.6g}")
print(f"MP_prop_person={np.mean(pr):.6g}")
for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_prop_person_{k}={sh * mq / np.mean(pr):.6g}")
print(f"MP_sen_person={np.mean(se):.6g}"); print(f"COEF_sen_person_1={mq / np.mean(se):.6g}")
sa, mqm, share = [], [], []
for s in (24, 25):
    for f in sorted(glob.glob(f"$QR/calib_mappo_s{s}/steps/omega_*.npz")):
        z = dict(np.load(f)); oid = int(os.path.basename(f)[6:9]); ref = -np.load(record_path("$NC", oid))["raw_rewards"]
        g = G("sac", "inter"); raw = z["raw_rewards"]; g.set_reference(ref); g.reset()
        p = np.array([g.step(raw[t], {}) for t in range(raw.shape[0])]); sa.append(p.mean()); mqm.append(-raw.mean()); share.append((p[-1] > 0).mean())
print(f"# sac (tol {C.GRID_SAC_TOL}) under MAPPO s24/s25 ep3000: MAPPO queue {np.mean(mqm):.6g}; share of intersections over the tolerance at episode end {np.mean(share):.3f}")
print(f"MP_sac_inter={np.mean(sa):.6g}")
for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_sac_inter_{k}={sh * np.mean(mqm) / np.mean(sa):.6g}")
PY
tail -14 $QR/coefs_veh.env
