#!/bin/bash
# 12-24 rerun, steps between the pi_NC training and the policy trainings (runs once, on one host):
#   1 wait for the IPPO run (tag q540nw, 3000 episodes, reward = waiting-time sum) and check convergence:
#     mean return of episodes 2001-2500 and 2501-3000 differ by less than 3 %  ->  otherwise NOT_CONVERGED and stop
#   2 record pi_NC on all omegas (no violations) -> nc_ref_w15, per-step measures linked to nc_ref_w15/eval/steps
#   3 calibration on 20 training omegas: c_k * mean P = 10 / 30 / 100 % of the base under pi_NC, for every term;
#     sufficiency for the pedestrian lines 40 (main), 30 and 50 s; bounded sacrifice under the earlier MAPPO s24 (it is 0 under pi_NC)
#   4 write coefs.env and GO (the per-host train_w15.sh wait for GO)
source ~/sumo-rl/fair-tsc/analysis/w15/env_w15.sh || exit 1
[ -n "$SKIP_CONV" ] || { while [ ! -e $Q/TRAIN_DONE_w ]; do sleep 60; done
python - > $Q/convergence.txt <<PY
import re, numpy as np
g = {}
for l in open("$Q/ippo_w_s24.txt"):
    m = re.search(r"ep=\s*(\d+) .*? G=(-?[\d.]+)", l)
    if m: g[int(m.group(1))] = float(m.group(2))
n = max(g); a = np.mean([g[e] for e in g if n - 1000 < e <= n - 500]); b = np.mean([g[e] for e in g if n - 500 < e <= n])
print(f"episodes {n}; mean return {n-999}-{n-500}: {a:.1f}; {n-499}-{n}: {b:.1f}; relative difference {abs(a-b)/abs(a):.4f}")
for i in range(0, n, 500): print(f"  {i+1}-{i+500}: {np.mean([g[e] for e in g if i < e <= i + 500]):.1f}")
print("CONVERGED" if n >= 3000 and abs(a - b) / abs(a) < 0.03 else "NOT_CONVERGED")
PY
grep -q "^CONVERGED" $Q/convergence.txt || { touch $Q/NOT_CONVERGED; exit 0; }; }
IPPO=$(ls -td $K/ippo_4x4_nyc_real_s24_q540nw_* | head -1); CK=${IPPO_CKPT:-$IPPO/final.pt}
bash record_nc_parallel.sh $CK $NC > $Q/record_nc.txt 2>&1
mkdir -p $NC/eval/steps; for f in $NC/eval_parts/part*/steps/omega_*.npz; do ln -sf $f $NC/eval/steps/; done
IDS="0 1 2 3 4 10 11 12 13 14 20 21 22 23 24 30 31 32 33 34"
for L in 40 30 50; do
  FAIR_TSC_SUFF_PERSON=1 FAIR_TSC_SUFF_PED_LINE=$L python -u evaluate_split.py --ckpt $CK --split train --omega-ids $IDS --nc-dir $NC \
    --out-dir $Q/calib_nc_p$L --method ippo --train-seed 24 > $Q/calib_nc_p$L.txt 2>&1 &
done
MAPPO=$(awk '$1 == "mappo" && $2 == 24 {print $3}' $O/quick540_clean/manifest_all.txt)
python -u evaluate_split.py --ckpt $MAPPO/ep_3000.pt --split train --omega-ids $IDS --nc-dir $NC \
  --out-dir $Q/calib_mappo --method mappo --train-seed 24 > $Q/calib_mappo.txt 2>&1 &
wait
python - > $Q/coefs.env <<PY
import numpy as np, glob
import config as C
from fairness import GridPenalty
def snaps(f):
    z = dict(np.load(f)); raw = z["raw_rewards"]
    return raw, [{k: v[t] for k, v in z.items() if k != "agent_ids" and v.shape[:1] == raw.shape[:1]} for t in range(raw.shape[0])]
def mean_p(d, ism, scale, ref=False):
    out = []
    for f in sorted(glob.glob(f"$Q/{d}/steps/omega_*.npz")):
        raw, ss = snaps(f)
        g = GridPenalty(ism, scale, C.DELTA_TIME, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE, C.GRID_THRESH, C.GRID_SAC_TOL)
        if ref: g.set_reference(dict(np.load(f"$NC/eval/steps/" + f.split("/")[-1]))["wait_s1"])
        out.append(np.mean([g.step(raw[t], ss[t]).mean() for t in range(raw.shape[0])]))
    assert len(out) == 20, (d, len(out)); return float(np.mean(out))
mq = float(np.mean([-dict(np.load(f))["raw_rewards"].mean() for f in sorted(glob.glob("$Q/calib_nc_p40/steps/omega_*.npz"))]))
print("# 12-24: pi_NC = IPPO on the waiting-time sum (vehicle = 1.5), no violations; 20 training omegas"); print(f"MQ={mq:.6g}")
for name, d, ism, scale, ref in (("util_person", "calib_nc_p40", "util", "person", False), ("sen_person", "calib_nc_p40", "sen", "person", False),
                                 ("suff_person", "calib_nc_p40", "suff", "person", False), ("suff30_person", "calib_nc_p30", "suff", "person", False),
                                 ("suff50_person", "calib_nc_p50", "suff", "person", False), ("equal_person", "calib_nc_p40", "equal", "person", False),
                                 ("thresh_person", "calib_nc_p40", "thresh", "person", False), ("prop_person", "calib_nc_p40", "prop", "person", False),
                                 ("sac_inter", "calib_mappo", "sac", "inter", True)):
    mp = mean_p(d, ism, scale, ref); print(f"MP_{name}={mp:.6g}")
    if ism in ("util", "sen"): print(f"COEF_{name}_1={mq / mp:.6g}")
    else:
        for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_{name}_{k}={sh * mq / mp:.6g}")
PY
[ $(grep -c "^COEF_" $Q/coefs.env) = 23 ] && touch $Q/GO || touch $Q/CALIB_FAILED
