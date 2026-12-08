"""T_ref for Fair-TSC: mean T_inter of pure MAPPO on the train omegas.

    python compute_t_ref.py --rows <mappo_seed1_eval>/episode_rows.csv ... --out t_ref.json

Each --rows file is evaluate_split.py output of one pure MAPPO checkpoint
(greedy, --split train, --nc-dir <NC_DIR>).  T_ref is the mean over all
rows (5 seeds x 40 train omegas), so test omegas never enter it.  Training
then uses FAIR_TSC_T_REF_FILE=t_ref.json:
    C_fair = T_inter / T_ref,  Gamma(t) / T_ref,  C_tar relative (0.8).
"""

import argparse
import csv
import json
import math
import time

import numpy as np

from scenarios import omegas_for


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    train_ids = {o.omega_id for o in omegas_for("train")}
    vals, per_file = [], {}
    for path in a.rows:
        with open(path, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)]
        bad = {r.get("method", "") for r in rows} - {"mappo"}
        if bad:
            raise ValueError(f"{path}: T_ref must come from pure MAPPO rows, found {sorted(bad)}")
        v = [float(r["T_inter"]) for r in rows if int(r["omega_id"]) in train_ids]
        v = [x for x in v if not math.isnan(x)]
        if not v:
            raise ValueError(f"{path}: no train-omega rows with T_inter (evaluate with --split train --nc-dir)")
        if r_det := [r for r in rows if str(r.get("deterministic", "1")) not in {"1", "True"}]:
            raise ValueError(f"{path}: {len(r_det)} stochastic rows; use greedy evaluation")
        per_file[path] = {"n": len(v), "mean": float(np.mean(v))}
        vals.extend(v)
    t_ref = float(np.mean(vals))
    out = {"T_ref": t_ref, "n_rows": len(vals), "std": float(np.std(vals)), "sources": per_file,
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
