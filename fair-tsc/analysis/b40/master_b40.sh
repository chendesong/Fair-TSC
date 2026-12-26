#!/bin/bash
# 12-25 rerun, the step between the MAPPO trainings and the other trainings (runs once, on one host):
#   1 wait for the 8 MAPPO runs (DONE_mappo); convergence on returns divided by the scenario mean, averaged over the seeds:
#     blocks 2001-2500 and 2501-3000 differ by less than 3 %  ->  otherwise NOT_CONVERGED and stop
#   2 MAPPO s24 (episode 3000) on the 40 training scenarios, no violations: per-step records for the calibration
#   3 coefficients: base B = COEF_UTIL * mean waiting-time sum under MAPPO;  c_k * mean P = 10 / 30 / 100 % of B
#     for suff (line 60 / 60 s), ptot, prop, equal, maxmin;  sen: COEF * mean P = B
#   4 write coefs.env and GO (the per-host train_b40.sh wait for GO)
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh || exit 1
while [ ! -e $Q/DONE_mappo ]; do sleep 60; done
[ -n "$SKIP_CONV" ] || { python - > $Q/convergence.txt <<PY
import re, glob, numpy as np
rel = []
for f in sorted(glob.glob("$Q/mappo_w0_s*.txt")):
    ep = [(int(m.group(1)), int(m.group(2)), float(m.group(3))) for m in (re.search(r"ep=\s*(\d+) .*?omega=\s*(\d+).*? G=(-?[\d.]+)", l) for l in open(f)) if m]
    n = max(e for e, _, _ in ep) if ep else 0
    last = [x for x in ep if x[0] > n - 2000]
    mu = {o: np.mean([g for _, oo, g in last if oo == o]) for o in {o for _, o, _ in last}}
    blk = lambda a, b: float(np.mean([g / mu[o] for e, o, g in last if a < e <= b]))
    a, b = blk(n - 1000, n - 500), blk(n - 500, n); rel.append((n, abs(a - b) / abs(a)))
    print(f"{f.split('/')[-1]}: episodes {n}; return / scenario mean {n-999}-{n-500}: {a:.4f}; {n-499}-{n}: {b:.4f}; relative difference {abs(a-b)/abs(a):.4f}")
ok = len(rel) == ${NSEED:-8} and all(n >= ${MIN_EP:-3000} for n, _ in rel) and float(np.mean([r for _, r in rel])) < 0.03
print(f"runs {len(rel)}; mean relative difference {np.mean([r for _, r in rel]):.4f}"); print("CONVERGED" if ok else "NOT_CONVERGED")
PY
grep -q "^CONVERGED" $Q/convergence.txt || [ -n "$CONV_SOFT" ] || { touch $Q/NOT_CONVERGED; exit 0; }; }   # CONV_SOFT=1 (trial runs): record the result and go on
MAPPO=$(ls -d $K/gutilperson_4x4_nyc_real_s24_${T}_2* | tail -1); CK=$MAPPO/ep_${LAST:-3000}.pt
for h in 0 1 2 3; do IDS=$(seq $((h * 10)) $((h * 10 + 9)) | tr '\n' ' ')
  FAIR_TSC_SUFF_PERSON=1 python -u evaluate_split.py --ckpt $CK --split train --omega-ids $IDS \
    --out-dir $Q/calib/h$h --method mappo --train-seed 24 > $Q/calib_h$h.txt 2>&1 &
done; wait
python - > $Q/coefs.env <<PY
import numpy as np, glob
import config as C
from fairness import GridPenalty
fs = sorted(glob.glob("$Q/calib/h*/steps/omega_*.npz")); assert len(fs) == 40, len(fs)
def mean_p(ism):
    out = []
    for f in fs:
        z = dict(np.load(f)); raw = z["raw_rewards"]
        g = GridPenalty(ism, "person", C.DELTA_TIME, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE, C.GRID_THRESH, C.GRID_SAC_TOL)
        out.append(np.mean([g.step(raw[t], {k: v[t] for k, v in z.items() if k != "agent_ids" and v.shape[:1] == raw.shape[:1]}).mean() for t in range(raw.shape[0])]))
    return float(np.mean(out))
B = $COEF_UTIL * mean_p("util")
print("# 12-25 rerun: calibrated under MAPPO s24 (episode ${LAST:-3000}), no violations, 40 training scenarios; sufficiency line 60 / 60 s")
print(f"COEF_UTIL=$COEF_UTIL"); print(f"BASE={B:.6g}")
for ism in ("sen", "suff", "ptot", "prop", "equal", "maxmin"):
    mp = mean_p(ism); print(f"MP_{ism}_person={mp:.6g}")
    if ism == "sen": print(f"COEF_{ism}_person_1={B / mp:.6g}")
    else:
        for k, sh in ((1, 0.1), (2, 0.3), (3, 1.0)): print(f"COEF_{ism}_person_{k}={sh * B / mp:.6g}")
PY
[ $(grep -c "^COEF_.*_person_" $Q/coefs.env) = 16 ] && ! grep -qi "nan\|inf" $Q/coefs.env && touch $Q/GO || touch $Q/CALIB_FAILED
echo "[$(date +%d-%H:%M:%S)] master: $(ls $Q | grep -x 'GO\|CALIB_FAILED')" >> $Q/pipeline.txt
