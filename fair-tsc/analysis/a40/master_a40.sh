#!/bin/bash
# All-flow rerun, steps between the pi_NC training and the policy trainings (runs once, on one host):
#   1 wait for the IPPO run (tag q540na) and check convergence on returns divided by the scenario mean (the 40 scenarios differ several-fold):
#     blocks 2001-2500 and 2501-3000 differ by less than 3 %  ->  otherwise NOT_CONVERGED and stop
#   2 record pi_NC on all 82 scenarios (no violations) -> nc_ref_a40
#   3 calibration on the 40 training scenarios: c_k * mean P = 10 / 30 / 100 % of the base under pi_NC, for every term
#     (sufficiency for the pedestrian lines 40, 30, 50 s; max-min); bounded sacrifice under the 12-24 MAPPO s24 (it is 0 under pi_NC)
#   4 write coefs.env and GO (the per-host train_a40.sh wait for GO); then evaluate pi_NC on val + test, m0-m4
source ~/sumo-rl/fair-tsc/analysis/a40/env_a40.sh || exit 1
[ -n "$SKIP_CONV" ] || { while [ ! -e $Q/TRAIN_DONE_w ]; do sleep 60; done
python - > $Q/convergence.txt <<PY
import re, numpy as np
ep = []
for l in open("$Q/ippo_w_s24.txt"):
    m = re.search(r"ep=\s*(\d+) .*?omega=\s*(\d+).*? G=(-?[\d.]+)", l)
    if m: ep.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
n = max(e for e, _, _ in ep) if ep else 0
last = [(e, o, g) for e, o, g in ep if e > n - 2000]
mu = {o: np.mean([g for _, oo, g in last if oo == o]) for o in {o for _, o, _ in last}}
blk = lambda a, b: float(np.mean([g / mu[o] for e, o, g in last if a < e <= b]))
a, b = blk(n - 1000, n - 500), blk(n - 500, n)
print(f"episodes {n}; return / scenario mean, {n-999}-{n-500}: {a:.4f}; {n-499}-{n}: {b:.4f}; relative difference {abs(a-b)/abs(a):.4f}")
for i in range(n - 2000, n, 250): print(f"  {i+1}-{i+250}: {blk(i, i + 250):.4f}")
print("CONVERGED" if n >= ${MIN_EP:-3000} and abs(a - b) / abs(a) < 0.03 else "NOT_CONVERGED")
PY
grep -q "^CONVERGED" $Q/convergence.txt || { touch $Q/NOT_CONVERGED; exit 0; }; }
IPPO=$(ls -td $K/ippo_4x4_nyc_real_s24_${NCTAG:-q540na}_* | head -1); CK=${IPPO_CKPT:-$IPPO/final.pt}
bash record_nc_parallel.sh $CK $NC > $Q/record_nc.txt 2>&1
mkdir -p $NC/eval/steps; for f in $NC/eval_parts/part*/steps/omega_*.npz; do ln -sf $f $NC/eval/steps/; done
MAPPO=$(awk '$1 == "gutilperson" && $2 == 24 {print $3}' $QW/manifest.txt)
for h in 0 1; do IDS=$(seq $((h * 20)) $((h * 20 + 19)) | tr '\n' ' ')
  for L in 40 30 50; do
    FAIR_TSC_SUFF_PERSON=1 FAIR_TSC_SUFF_PED_LINE=$L python -u evaluate_split.py --ckpt $CK --split train --omega-ids $IDS --nc-dir $NC \
      --out-dir $Q/calib_nc_p$L/h$h --method ippo --train-seed 24 > $Q/calib_nc_p${L}_h$h.txt 2>&1 &
  done
  python -u evaluate_split.py --ckpt $MAPPO/ep_3000.pt --split train --omega-ids $IDS --nc-dir $NC \
    --out-dir $Q/calib_mappo/h$h --method mappo --train-seed 24 > $Q/calib_mappo_h$h.txt 2>&1 &
done; wait
python - > $Q/coefs.env <<PY
import numpy as np, glob
import config as C
from fairness import GridPenalty
def snaps(f):
    z = dict(np.load(f)); raw = z["raw_rewards"]
    return raw, [{k: v[t] for k, v in z.items() if k != "agent_ids" and v.shape[:1] == raw.shape[:1]} for t in range(raw.shape[0])]
def mean_p(d, ism, scale, ref=False):
    out = []
    for f in sorted(glob.glob(f"$Q/{d}/h*/steps/omega_*.npz")):
        raw, ss = snaps(f)
        g = GridPenalty(ism, scale, C.DELTA_TIME, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE, C.GRID_THRESH, C.GRID_SAC_TOL)
        if ref: g.set_reference(dict(np.load(f"$NC/eval/steps/" + f.split("/")[-1]))["wait_s1"])
        out.append(np.mean([g.step(raw[t], ss[t]).mean() for t in range(raw.shape[0])]))
    assert len(out) == 40, (d, len(out)); return float(np.mean(out))
mq = float(np.mean([-dict(np.load(f))["raw_rewards"].mean() for f in sorted(glob.glob("$Q/calib_nc_p40/h*/steps/omega_*.npz"))]))
print("# all-flow rerun: pi_NC = IPPO on the waiting-time sum (vehicle = 1.5), no violations; 40 training scenarios"); print(f"MQ={mq:.6g}")
for name, d, ism, scale, ref in (("util_person", "calib_nc_p40", "util", "person", False), ("sen_person", "calib_nc_p40", "sen", "person", False),
                                 ("suff_person", "calib_nc_p40", "suff", "person", False), ("suff30_person", "calib_nc_p30", "suff", "person", False),
                                 ("suff50_person", "calib_nc_p50", "suff", "person", False), ("equal_person", "calib_nc_p40", "equal", "person", False),
                                 ("thresh_person", "calib_nc_p40", "thresh", "person", False), ("prop_person", "calib_nc_p40", "prop", "person", False),
                                 ("maxmin_person", "calib_nc_p40", "maxmin", "person", False), ("sac_inter", "calib_mappo", "sac", "inter", True)):
    mp = mean_p(d, ism, scale, ref); print(f"MP_{name}={mp:.6g}")
    if ism in ("util", "sen"): print(f"COEF_{name}_1={mq / mp:.6g}")
    else:
        for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_{name}_{k}={sh * mq / mp:.6g}")
PY
[ $(grep -c "^COEF_" $Q/coefs.env) = 26 ] && ! grep -q "nan\|inf" $Q/coefs.env && touch $Q/GO || { touch $Q/CALIB_FAILED; exit 0; }
echo "pi_NC 24 $IPPO" > $Q/manifest_nc.txt
bash analysis/a40/eval_a40.sh $Q/manifest_nc.txt
